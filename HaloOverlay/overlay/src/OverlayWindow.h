#pragma once

#include <vector>

#include <d2d1_1.h>
#include <d3d11.h>
#include <dcomp.h>
#include <dxgi1_2.h>
#include <windows.h>
#include <wrl/client.h>

#include "HaloMath.h"

namespace halo
{
struct MonitorSet
{
    bool hasPrimary = false;
    RECT primary{};
    std::vector<RECT> others;
};

/** Index 0 and out-of-range indices select the primary monitor; 1..N select non-primary monitors. */
RECT PickMonitorRect(const MonitorSet& monitors, int index);

/**
 * Full-monitor, click-through, topmost window that never takes focus. Content is a premultiplied-alpha
 * swap chain attached through DirectComposition and drawn with Direct2D.
 *
 * WM_DPICHANGED adopts the rect Windows recommends and rebuilds the swap-chain buffers; WM_DISPLAYCHANGE
 * re-resolves the configured monitor and does the same. The frame loop re-reads size and DPI every frame.
 * If a buffer rebuild fails the old size is kept (the window is resized but the next Begin may draw nothing);
 * moving the window to another monitor at runtime is not supported, only the configured monitor is followed.
 */
class OverlayWindow
{
public:
    static constexpr DWORD kExStyle = WS_EX_TOPMOST | WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE |
        WS_EX_TOOLWINDOW | WS_EX_NOREDIRECTIONBITMAP;

    enum class SyncStatus { Ok, Recreated, Failed };
    enum class EndStatus { Ok, DeviceLost, Failed };

    OverlayWindow() = default;
    ~OverlayWindow();
    OverlayWindow(const OverlayWindow&) = delete;
    OverlayWindow& operator=(const OverlayWindow&) = delete;

    bool Create(int monitor);
    bool RecreateResources();
    bool ConsumeDisplayChange();
    SyncStatus ResizeToMonitor();

    HWND Hwnd() const { return hwnd_; }
    HANDLE FrameLatencyHandle() const { return frameLatencyHandle_; }
    ID2D1DeviceContext* Begin();   // cleared to transparent
    EndStatus End();
    Vec2 SizePixels() const { return {static_cast<double>(width_), static_cast<double>(height_)}; }
    ID2D1Factory1* Factory() const { return factory_.Get(); }

private:
    static LRESULT CALLBACK WindowProc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam);
    bool CreateDeviceResources();
    void DestroyDeviceResources();
    bool CreateBackBuffer();
    SyncStatus ResizeToRect(const RECT& rect);

    int monitorIndex_ = 0;
    HWND hwnd_ = nullptr;
    HANDLE frameLatencyHandle_ = nullptr;
    UINT swapChainFlags_ = 0;
    bool displayChanged_ = false;
    UINT width_ = 0, height_ = 0;
    Microsoft::WRL::ComPtr<ID3D11Device> d3d_;
    Microsoft::WRL::ComPtr<IDXGISwapChain1> swapChain_;
    Microsoft::WRL::ComPtr<IDCompositionDevice> dcomp_;
    Microsoft::WRL::ComPtr<IDCompositionTarget> target_;
    Microsoft::WRL::ComPtr<IDCompositionVisual> visual_;
    Microsoft::WRL::ComPtr<ID2D1Factory1> factory_;
    Microsoft::WRL::ComPtr<ID2D1DeviceContext> dc_;
    Microsoft::WRL::ComPtr<ID2D1Bitmap1> backBuffer_;
};
}
