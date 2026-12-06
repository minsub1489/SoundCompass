#include <algorithm>
#include <cmath>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>

#include <wincodec.h>
#include <timeapi.h>

#include "Config.h"
#include "OverlayWindow.h"
#include "Painter.h"
#include "Protocol.h"
#include "Scene.h"
#include "UdpReceiver.h"

namespace
{
enum HotkeyId { kLabels = 1, kQuit = 2 };

struct CoInitGuard
{
    bool active = false;
    CoInitGuard()
    {
        const HRESULT hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
        active = SUCCEEDED(hr);
    }
    ~CoInitGuard()
    {
        if (active) { CoUninitialize(); }
    }
    CoInitGuard(const CoInitGuard&) = delete;
    CoInitGuard& operator=(const CoInitGuard&) = delete;
};

struct TimerPeriodGuard
{
    bool active = false;
    explicit TimerPeriodGuard(UINT periodMs) : active(timeBeginPeriod(periodMs) == TIMERR_NOERROR), period_(periodMs) {}
    ~TimerPeriodGuard()
    {
        if (active) { timeEndPeriod(period_); }
    }
    TimerPeriodGuard(const TimerPeriodGuard&) = delete;
    TimerPeriodGuard& operator=(const TimerPeriodGuard&) = delete;
private:
    UINT period_ = 1;
};

double Now()
{
    static const double frequency = []
    {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return static_cast<double>(f.QuadPart);
    }();
    LARGE_INTEGER counter;
    QueryPerformanceCounter(&counter);
    return static_cast<double>(counter.QuadPart) / frequency;
}

std::filesystem::path ExeDir()
{
    std::wstring path(MAX_PATH, L'\0');
    for (;;)
    {
        const DWORD len = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
        if (len == 0) { return std::filesystem::current_path(); }
        if (len < path.size())
        {
            path.resize(len);
            return std::filesystem::path(path).parent_path();
        }
        if (path.size() >= 32768) { return std::filesystem::path(path).parent_path(); }
        path.resize(path.size() * 2);
    }
}

std::wstring Utf8ToWide(std::string_view text)
{
    if (text.empty()) { return {}; }
    const int needed = MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    if (needed <= 0) { return std::wstring(text.begin(), text.end()); }
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), needed);
    return out;
}

/** --stats: every 10 s, frames per second, Paint CPU time, and UDP-to-Present latency appended to halo_stats.log. */
struct Stats
{
    bool on = false;
    double start = 0.0, paintSum = 0.0, paintMax = 0.0;
    double udpSum = 0.0, udpMax = 0.0;
    int frames = 0, udpSamples = 0;

    void UdpPresented(double udpSeconds)
    {
        if (!on) { return; }
        ++udpSamples;
        udpSum += udpSeconds;
        udpMax = std::max(udpMax, udpSeconds);
    }

    void Frame(double now, double paintSeconds)
    {
        if (!on) { return; }
        if (frames == 0) { start = now - 1e-9; }
        ++frames;
        paintSum += paintSeconds;
        paintMax = std::max(paintMax, paintSeconds);
        if (now - start < 10.0) { return; }
        const double udpMean = udpSamples > 0 ? 1000.0 * udpSum / udpSamples : 0.0;
        std::ofstream(ExeDir() / "halo_stats.log", std::ios::app) << "fps=" << frames / (now - start)
            << " paint_ms_mean=" << 1000.0 * paintSum / frames << " paint_ms_max=" << 1000.0 * paintMax
            << " udp_to_paint_ms_mean=" << udpMean << " udp_to_paint_ms_max=" << 1000.0 * udpMax << "\n";
        frames = udpSamples = 0;
        paintSum = paintMax = udpSum = udpMax = 0.0;
    }
};

/** Exit code 0 when the window has every overlay style and did not take the foreground. */
int SelfTestWindow(const halo::Config& config)
{
    halo::OverlayWindow window;
    if (!window.Create(config.monitor)) { return 1; }
    if (!window.Begin() || window.End() != halo::OverlayWindow::EndStatus::Ok) { return 1; }
    const auto style = static_cast<DWORD>(GetWindowLongPtrW(window.Hwnd(), GWL_EXSTYLE));
    const bool styled = (style & halo::OverlayWindow::kExStyle) == halo::OverlayWindow::kExStyle;
    return styled && GetForegroundWindow() != window.Hwnd() ? 0 : 1;
}
}

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR commandLine, int)
{
    // Physical pixels: the overlay must cover the monitor exactly and stay sharp at any scaling.
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    const std::filesystem::path exeDir = ExeDir();
    const halo::Config config = halo::LoadConfig(exeDir / "halo_overlay.json");
    if (std::wstring(commandLine).find(L"--selftest-window") != std::wstring::npos) { return SelfTestWindow(config); }

    halo::UdpReceiver receiver(config.port);
    if (!receiver.Ok())
    {
        const std::wstring text = L"Cannot listen on 127.0.0.1:" + std::to_wstring(config.port) + L". Is another overlay running?";
        MessageBoxW(nullptr, text.c_str(), L"SoundCompass Halo", MB_ICONERROR);
        return 1;
    }
    halo::OverlayWindow window;
    if (!window.Create(config.monitor))
    {
        MessageBoxW(nullptr, L"Cannot create the overlay window (Direct3D 11 / DirectComposition).", L"SoundCompass Halo", MB_ICONERROR);
        return 1;
    }
    if (!halo::RegisterHotkeyText(window.Hwnd(), kQuit, config.quitHotkey))
    {
        // No taskbar entry and no focus: without its quit key the overlay could only be ended from Task Manager.
        const std::wstring key = Utf8ToWide(config.quitHotkey);
        MessageBoxW(nullptr, (L"The quit hotkey " + key + L" is invalid or used by another program.\n"
            L"Set another quit_hotkey in halo_overlay.json next to HaloOverlay.exe.").c_str(), L"SoundCompass Halo", MB_ICONERROR);
        return 1;
    }
    if (!halo::RegisterHotkeyText(window.Hwnd(), kLabels, config.labelsHotkey))
    {
        OutputDebugStringA(("HaloOverlay: labels hotkey " + config.labelsHotkey + " unavailable, continuing without it\n").c_str());
    }
    Stats stats;
    stats.on = std::wstring(commandLine).find(L"--stats") != std::wstring::npos;

    CoInitGuard coInit;
    Microsoft::WRL::ComPtr<IWICImagingFactory> wic;
    CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&wic));

    const std::filesystem::path iconsDir = exeDir / "icons";
    std::unique_ptr<halo::Painter> painter;
    const auto initPainter = [&]()
    {
        ID2D1DeviceContext* dc = window.Begin();
        if (!dc) { return false; }
        auto next = std::make_unique<halo::Painter>(dc, wic.Get(), iconsDir);
        if (window.End() != halo::OverlayWindow::EndStatus::Ok || !next->Ok()) { return false; }
        painter = std::move(next);
        return true;
    };
    if (!initPainter())
    {
        MessageBoxW(nullptr, L"Cannot initialize Direct2D / DirectWrite resources.", L"SoundCompass Halo", MB_ICONERROR);
        return 1;
    }

    halo::PaintParams params;
    const auto refreshMetrics = [&]()
    {
        params.sizePixels = window.SizePixels();
        params.dpiScale = static_cast<float>(std::max<UINT>(96, GetDpiForWindow(window.Hwnd()))) / 96.0f;
    };
    refreshMetrics();
    params.pitchDegrees = config.viewPitchDegrees;

    halo::SceneConfig sceneConfig;
    sceneConfig.srcFilter = config.src;
    sceneConfig.maxMarkers = config.maxMarkers;
    halo::Scene scene(sceneConfig);
    bool labels = false;
    bool drawnIdle = false;
    bool frameSlotReady = (window.FrameLatencyHandle() == nullptr);
    bool hasPendingUdp = false;
    double pendingUdpAt = 0.0;
    constexpr double kFramePeriod = 1.0 / 64.0;
    double lastFrame = -1.0;
    TimerPeriodGuard timerPeriod(1); // 1 ms wait resolution for frame pacing; restored on exit
    for (;;)
    {
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE))
        {
            if (msg.message == WM_QUIT) { return 0; }
            if (msg.message == WM_HOTKEY && msg.wParam == kQuit) { DestroyWindow(window.Hwnd()); }
            if (msg.message == WM_HOTKEY && msg.wParam == kLabels) { labels = !labels; drawnIdle = false; }
            DispatchMessageW(&msg);
        }
        if (window.ConsumeDisplayChange())
        {
            const auto sync = window.ResizeToMonitor();
            if (sync == halo::OverlayWindow::SyncStatus::Recreated)
            {
                if (!initPainter()) { return 1; }
                frameSlotReady = (window.FrameLatencyHandle() == nullptr);
            }
            if (sync == halo::OverlayWindow::SyncStatus::Failed)
            {
                if (!window.RecreateResources() || !initPainter()) { return 1; }
                frameSlotReady = (window.FrameLatencyHandle() == nullptr);
            }
            refreshMetrics();
            drawnIdle = false;
        }
        const double now = Now();
        const std::vector<std::string> datagrams = receiver.Drain();
        if (!datagrams.empty() && !hasPendingUdp)
        {
            pendingUdpAt = now;
            hasPendingUdp = true;
        }
        for (const std::string& datagram : datagrams)
        {
            if (auto message = halo::ParseMessage(datagram)) { scene.Apply(*message, now); }
        }

        const bool idle = scene.Idle(now);
        const double sinceFrame = now - lastFrame;
        if ((!idle || !drawnIdle) && (!frameSlotReady || sinceFrame < kFramePeriod))
        {
            // Keep draining UDP and Win32 messages while waiting for the swap chain or ~60 Hz cadence.
            HANDLE handles[2] = {receiver.Event(), window.FrameLatencyHandle()};
            const DWORD handleCount = (!frameSlotReady && handles[1] != nullptr) ? 2 : 1;
            const DWORD waitMs = (sinceFrame < kFramePeriod)
                ? static_cast<DWORD>(std::max(1.0, std::ceil((kFramePeriod - sinceFrame) * 1000.0)))
                : INFINITE;
            const DWORD waited = MsgWaitForMultipleObjects(handleCount, handles, FALSE, waitMs, QS_ALLINPUT);
            if (handleCount == 2 && waited == WAIT_OBJECT_0 + 1) { frameSlotReady = true; }
            continue;
        }
        if (!idle || !drawnIdle)
        {
            lastFrame = now;
            params.labels = labels;
            params.now = now;
            if (!window.Begin())
            {
                if (!window.RecreateResources() || !initPainter()) { return 1; }
                frameSlotReady = (window.FrameLatencyHandle() == nullptr);
                refreshMetrics();
                drawnIdle = false;
                continue;
            }
            const double paintStart = Now();
            painter->Paint(scene.Snapshot(now), params);
            const double paintSeconds = Now() - paintStart;
            const auto endStatus = window.End();
            if (endStatus != halo::OverlayWindow::EndStatus::Ok)
            {
                if (!window.RecreateResources() || !initPainter()) { return 1; }
                frameSlotReady = (window.FrameLatencyHandle() == nullptr);
                refreshMetrics();
                drawnIdle = false;
                continue;
            }
            frameSlotReady = (window.FrameLatencyHandle() == nullptr);
            if (hasPendingUdp)
            {
                stats.UdpPresented(Now() - pendingUdpAt);
                hasPendingUdp = false;
            }
            stats.Frame(now, paintSeconds);
            drawnIdle = idle;
        }
        if (idle)
        {
            HANDLE handles[2] = {receiver.Event(), window.FrameLatencyHandle()};
            const DWORD handleCount = (!frameSlotReady && handles[1] != nullptr) ? 2 : 1;
            const DWORD waited = MsgWaitForMultipleObjects(handleCount, handles, FALSE, INFINITE, QS_ALLINPUT);
            if (handleCount == 2 && waited == WAIT_OBJECT_0 + 1) { frameSlotReady = true; }
        }
    }
}
