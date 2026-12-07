#include "OverlayWindow.h"

#include <algorithm>
#include <dxgi1_3.h>

using Microsoft::WRL::ComPtr;

namespace halo
{
namespace
{
BOOL CALLBACK CollectMonitor(HMONITOR monitor, HDC, LPRECT, LPARAM data)
{
    auto* set = reinterpret_cast<MonitorSet*>(data);
    MONITORINFO info{sizeof(info)};
    if (!GetMonitorInfoW(monitor, &info)) { return TRUE; }
    if ((info.dwFlags & MONITORINFOF_PRIMARY) != 0)
    {
        set->hasPrimary = true;
        set->primary = info.rcMonitor;
    }
    else
    {
        set->others.push_back(info.rcMonitor);
    }
    return TRUE;
}

RECT MonitorRect(int index)
{
    MonitorSet set;
    EnumDisplayMonitors(nullptr, nullptr, CollectMonitor, reinterpret_cast<LPARAM>(&set));
    if (!set.hasPrimary)
    {
        MONITORINFO info{sizeof(info)};
        if (GetMonitorInfoW(MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY), &info))
        {
            set.hasPrimary = true;
            set.primary = info.rcMonitor;
        }
    }
    return PickMonitorRect(set, index);
}
}

RECT PickMonitorRect(const MonitorSet& monitors, int index)
{
    if (index >= 1 && index <= static_cast<int>(monitors.others.size()))
    {
        return monitors.others[static_cast<size_t>(index - 1)];
    }
    if (monitors.hasPrimary) { return monitors.primary; }
    if (!monitors.others.empty()) { return monitors.others.front(); }
    return RECT{0, 0, 1920, 1080};
}

OverlayWindow::~OverlayWindow()
{
    DestroyDeviceResources();
    if (hwnd_ && IsWindow(hwnd_))
    {
        SetWindowLongPtrW(hwnd_, GWLP_USERDATA, 0);
        DestroyWindow(hwnd_);
    }
    hwnd_ = nullptr;
}

LRESULT CALLBACK OverlayWindow::WindowProc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam)
{
    if (message == WM_NCCREATE)
    {
        const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lparam);
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
    }
    auto* self = reinterpret_cast<OverlayWindow*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    switch (message)
    {
    case WM_MOUSEACTIVATE: return MA_NOACTIVATE;
    case WM_NCHITTEST: return HTTRANSPARENT;
    case WM_DPICHANGED:
        if (self && lparam)
        {
            self->ResizeToRect(*reinterpret_cast<const RECT*>(lparam));
        }
        return 0;
    case WM_DISPLAYCHANGE:
        if (self) { self->displayChanged_ = true; }
        return 0;
    case WM_DESTROY:
        if (self) { self->hwnd_ = nullptr; }
        PostQuitMessage(0);
        return 0;
    default: return DefWindowProcW(hwnd, message, wparam, lparam);
    }
}

bool OverlayWindow::Create(int monitor)
{
    monitorIndex_ = monitor;
    const HINSTANCE instance = GetModuleHandleW(nullptr);
    WNDCLASSEXW wc{sizeof(wc)};
    wc.lpfnWndProc = &OverlayWindow::WindowProc;
    wc.hInstance = instance;
    wc.lpszClassName = L"SoundCompassHaloOverlay";
    RegisterClassExW(&wc);

    const RECT rect = MonitorRect(monitorIndex_);
    width_ = static_cast<UINT>(std::max<LONG>(1, rect.right - rect.left));
    height_ = static_cast<UINT>(std::max<LONG>(1, rect.bottom - rect.top));
    hwnd_ = CreateWindowExW(kExStyle, wc.lpszClassName, L"SoundCompass Halo", WS_POPUP, rect.left, rect.top,
        static_cast<int>(width_), static_cast<int>(height_), nullptr, nullptr, instance, this);
    if (!hwnd_) { return false; }

    if (!CreateDeviceResources())
    {
        DestroyWindow(hwnd_);
        hwnd_ = nullptr;
        return false;
    }

    ShowWindow(hwnd_, SW_SHOWNOACTIVATE);
    return true;
}

bool OverlayWindow::CreateDeviceResources()
{
    if (FAILED(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            nullptr, 0, D3D11_SDK_VERSION, &d3d_, nullptr, nullptr)))
    {
        DestroyDeviceResources();
        return false;
    }
    ComPtr<IDXGIDevice> dxgiDevice;
    ComPtr<IDXGIAdapter> adapter;
    ComPtr<IDXGIFactory2> dxgiFactory;
    if (FAILED(d3d_.As(&dxgiDevice)) || FAILED(dxgiDevice->GetAdapter(&adapter)) ||
        FAILED(adapter->GetParent(IID_PPV_ARGS(&dxgiFactory))))
    {
        DestroyDeviceResources();
        return false;
    }

    DXGI_SWAP_CHAIN_DESC1 desc{};
    desc.Width = width_;
    desc.Height = height_;
    desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    desc.SampleDesc.Count = 1;
    desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    desc.BufferCount = 2;
    desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL;
    desc.AlphaMode = DXGI_ALPHA_MODE_PREMULTIPLIED;
    desc.Flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
    if (FAILED(dxgiFactory->CreateSwapChainForComposition(d3d_.Get(), &desc, nullptr, &swapChain_)))
    {
        desc.Flags = 0;
        if (FAILED(dxgiFactory->CreateSwapChainForComposition(d3d_.Get(), &desc, nullptr, &swapChain_)))
        {
            DestroyDeviceResources();
            return false;
        }
    }
    swapChainFlags_ = desc.Flags;
    if ((swapChainFlags_ & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT) != 0)
    {
        ComPtr<IDXGISwapChain2> swapChain2;
        if (SUCCEEDED(swapChain_.As(&swapChain2)))
        {
            swapChain2->SetMaximumFrameLatency(1);
            frameLatencyHandle_ = swapChain2->GetFrameLatencyWaitableObject();
        }
    }

    if (FAILED(DCompositionCreateDevice(dxgiDevice.Get(), IID_PPV_ARGS(&dcomp_))) ||
        FAILED(dcomp_->CreateTargetForHwnd(hwnd_, TRUE, &target_)) || FAILED(dcomp_->CreateVisual(&visual_)) ||
        FAILED(visual_->SetContent(swapChain_.Get())) || FAILED(target_->SetRoot(visual_.Get())) ||
        FAILED(dcomp_->Commit()))
    {
        DestroyDeviceResources();
        return false;
    }

    ComPtr<ID2D1Device> d2dDevice;
    if (FAILED(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, factory_.GetAddressOf())) ||
        FAILED(factory_->CreateDevice(dxgiDevice.Get(), &d2dDevice)) ||
        FAILED(d2dDevice->CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE, &dc_)))
    {
        DestroyDeviceResources();
        return false;
    }
    if (!CreateBackBuffer())
    {
        DestroyDeviceResources();
        return false;
    }
    return true;
}

bool OverlayWindow::CreateBackBuffer()
{
    ComPtr<IDXGISurface> surface;
    const D2D1_BITMAP_PROPERTIES1 props = D2D1::BitmapProperties1(
        D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
        D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_PREMULTIPLIED));
    if (FAILED(swapChain_->GetBuffer(0, IID_PPV_ARGS(&surface))) ||
        FAILED(dc_->CreateBitmapFromDxgiSurface(surface.Get(), &props, &backBuffer_)))
    {
        return false;
    }
    dc_->SetTarget(backBuffer_.Get());
    return true;
}

void OverlayWindow::DestroyDeviceResources()
{
    if (dc_) { dc_->SetTarget(nullptr); }
    if (frameLatencyHandle_)
    {
        CloseHandle(frameLatencyHandle_);
        frameLatencyHandle_ = nullptr;
    }
    swapChainFlags_ = 0;
    backBuffer_.Reset();
    dc_.Reset();
    factory_.Reset();
    visual_.Reset();
    target_.Reset();
    dcomp_.Reset();
    swapChain_.Reset();
    d3d_.Reset();
}

bool OverlayWindow::RecreateResources()
{
    if (!hwnd_) { return false; }
    DestroyDeviceResources();
    return CreateDeviceResources();
}

bool OverlayWindow::ConsumeDisplayChange()
{
    const bool changed = displayChanged_;
    displayChanged_ = false;
    return changed;
}

OverlayWindow::SyncStatus OverlayWindow::ResizeToRect(const RECT& rect)
{
    if (!hwnd_ || !swapChain_ || !dc_) { return SyncStatus::Failed; }
    const UINT newW = static_cast<UINT>(std::max<LONG>(1, rect.right - rect.left));
    const UINT newH = static_cast<UINT>(std::max<LONG>(1, rect.bottom - rect.top));
    SetWindowPos(hwnd_, HWND_TOPMOST, rect.left, rect.top, static_cast<int>(newW), static_cast<int>(newH),
        SWP_NOACTIVATE);
    if (newW == width_ && newH == height_) { return SyncStatus::Ok; }

    width_ = newW;
    height_ = newH;
    dc_->SetTarget(nullptr);
    backBuffer_.Reset();
    if (FAILED(swapChain_->ResizeBuffers(0, width_, height_, DXGI_FORMAT_UNKNOWN, swapChainFlags_)) ||
        !CreateBackBuffer() || FAILED(dcomp_->Commit()))
    {
        return RecreateResources() ? SyncStatus::Recreated : SyncStatus::Failed;
    }
    return SyncStatus::Ok;
}

OverlayWindow::SyncStatus OverlayWindow::ResizeToMonitor()
{
    return ResizeToRect(MonitorRect(monitorIndex_));
}

ID2D1DeviceContext* OverlayWindow::Begin()
{
    if (!dc_) { return nullptr; }
    dc_->BeginDraw();
    dc_->Clear(D2D1::ColorF(0, 0, 0, 0));
    return dc_.Get();
}

OverlayWindow::EndStatus OverlayWindow::End()
{
    if (!dc_ || !swapChain_) { return EndStatus::Failed; }
    const HRESULT drawHr = dc_->EndDraw();
    if (drawHr == D2DERR_RECREATE_TARGET) { return EndStatus::DeviceLost; }
    const HRESULT presentHr = swapChain_->Present(1, 0);
    if (presentHr == DXGI_ERROR_DEVICE_REMOVED || presentHr == DXGI_ERROR_DEVICE_RESET)
    {
        return EndStatus::DeviceLost;
    }
    return (SUCCEEDED(drawHr) && SUCCEEDED(presentHr)) ? EndStatus::Ok : EndStatus::Failed;
}
}
