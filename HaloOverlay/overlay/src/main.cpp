#include <algorithm>
#include <cmath>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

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
enum HotkeyId { kLabels = 1, kQuit = 2, kToggle = 3, kMode = 4, kRecenter = 5 };

/** Mouse-look hides the cursor; the desktop and game menus show it, and those moves must not tilt the ring. */
bool CursorHidden()
{
    CURSORINFO info{sizeof(info)};
    // ShowCursor(FALSE) clears CURSOR_SHOWING; SetCursor(nullptr) leaves it set but with no cursor image.
    return GetCursorInfo(&info) && (!(info.flags & CURSOR_SHOWING) || info.hCursor == nullptr);
}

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

    void Flush(double now)
    {
        if (frames == 0) { return; }
        std::ofstream(ExeDir() / "halo_stats.log", std::ios::app) << "fps=" << frames / (now - start)
            << " paint_ms_mean=" << 1000.0 * paintSum / frames << " paint_ms_max=" << 1000.0 * paintMax << "\n";
        frames = 0;
        paintSum = paintMax = 0.0;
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

/**
 * `--selftest-window --stats`: 180 frames of a fixed four-sound scene on the real swap chain, logged in the
 * same halo_stats.log format as a normal run. This is how PERF_KO.md measures paint CPU without leaving an
 * unattended overlay on screen.
 */
void PaintBenchmark(halo::OverlayWindow& window, const halo::Config& config)
{
    const HRESULT com = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    if (FAILED(com) && com != RPC_E_CHANGED_MODE) { return; }
    {
        Microsoft::WRL::ComPtr<IWICImagingFactory> wic;
        if (SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&wic))) && wic)
        {
            halo::Painter painter(window.Begin(), wic.Get(), ExeDir() / "icons");
            window.End();
            std::vector<halo::Mark> marks;
            const char* classes[] = {"Gunshot", "Footstep", "Door", "Explosion"};
            for (int i = 0; i < 4; ++i)
            {
                halo::Mark mark;
                mark.cls = classes[i];
                mark.az = -120.0f + 80.0f * i;
                mark.distM = 4.0f + 9.0f * i;
                mark.alpha = 0.9f;
                mark.importance = 0.5f + 0.1f * i;
                mark.marker = true;
                mark.onsetAge = 2.0f;
                mark.trail.Observe(0.7f, 0.0, 0.0f, 0.6f, 0.8f);
                marks.push_back(mark);
            }
            halo::PaintParams params;
            params.sizePixels = window.SizePixels();
            params.pitchDegrees = config.viewPitchDegrees;
            params.vehicleIcon = config.vehicleIcon;
            params.dpiScale = static_cast<float>(GetDpiForWindow(window.Hwnd())) / 96.0f;
            Stats stats;
            stats.on = true;
            for (int frame = 0; frame < 180; ++frame)
            {
                const double now = Now();
                window.Begin();
                const double paintStart = Now();
                painter.Paint(marks, params);
                const double paintSeconds = Now() - paintStart;
                window.End();
                stats.Frame(now, paintSeconds);
            }
            stats.Flush(Now());
        }
    }
    if (SUCCEEDED(com)) { CoUninitialize(); }
}

/** Exit code 0 when the window has every overlay style, resizes and did not take the foreground. */
int SelfTestWindow(const halo::Config& config, bool stats)
{
    halo::OverlayWindow window;
    if (!window.Create(config.monitor)) { return 1; }
    if (!window.Begin() || window.End() != halo::OverlayWindow::EndStatus::Ok) { return 1; }
    const auto style = static_cast<DWORD>(GetWindowLongPtrW(window.Hwnd(), GWL_EXSTYLE));
    const bool styled = (style & halo::OverlayWindow::kExStyle) == halo::OverlayWindow::kExStyle;
    if (stats) { PaintBenchmark(window, config); }

    // Same path a DPI change takes: the suggested rect arrives through WM_DPICHANGED and the buffers rebuild.
    const halo::Vec2 before = window.SizePixels();
    const UINT targetWidth = static_cast<UINT>(before.x) / 2;
    const UINT targetHeight = static_cast<UINT>(before.y) / 2;
    RECT suggested{0, 0, static_cast<LONG>(targetWidth), static_cast<LONG>(targetHeight)};
    SendMessageW(window.Hwnd(), WM_DPICHANGED, MAKELPARAM(96, 96), reinterpret_cast<LPARAM>(&suggested));
    const halo::Vec2 after = window.SizePixels();
    const bool resized = after.x == targetWidth && after.y == targetHeight;
    window.Begin();
    window.End();
    return styled && resized && GetForegroundWindow() != window.Hwnd() ? 0 : 1;
}
}

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR commandLine, int)
{
    // Physical pixels: the overlay must cover the monitor exactly and stay sharp at any scaling.
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    std::string configProblems;
    const std::filesystem::path exeDir = ExeDir();
    halo::Config config = halo::LoadConfig(exeDir / "halo_overlay.json", &configProblems);
    const std::wstring arguments(commandLine);
    // launch_halo.bat asks which mode to use and overrides mouse_pitch_hidden_cursor_only with one of these.
    if (arguments.find(L"--mouse-pitch-any-cursor") != std::wstring::npos) { config.mousePitchHiddenCursorOnly = false; }
    if (arguments.find(L"--mouse-pitch-hidden-cursor") != std::wstring::npos) { config.mousePitchHiddenCursorOnly = true; }
    const bool statsOn = arguments.find(L"--stats") != std::wstring::npos;
    if (arguments.find(L"--selftest-window") != std::wstring::npos) { return SelfTestWindow(config, statsOn); }
    if (!configProblems.empty())
    {
        const std::wstring text(configProblems.begin(), configProblems.end());
        MessageBoxW(nullptr, (L"The overlay config was corrected:\n\n" + text).c_str(), L"SoundCompass Halo",
            MB_ICONWARNING);
    }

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
    if (!halo::RegisterHotkeyText(window.Hwnd(), kToggle, config.toggleHotkey))
    {
        OutputDebugStringA(("HaloOverlay: toggle hotkey " + config.toggleHotkey + " unavailable, continuing without it\n").c_str());
    }
    if (!halo::RegisterHotkeyText(window.Hwnd(), kMode, config.modeHotkey))
    {
        OutputDebugStringA(("HaloOverlay: mode hotkey " + config.modeHotkey + " unavailable, continuing without it\n").c_str());
    }
    if (!halo::RegisterHotkeyText(window.Hwnd(), kRecenter, config.recenterHotkey))
    {
        OutputDebugStringA(("HaloOverlay: recenter hotkey " + config.recenterHotkey + " unavailable, continuing without it\n").c_str());
    }
    // Background mouse input (the overlay never has focus) to estimate the game camera pitch.
    const bool mousePitchOn = config.mousePitchDegreesPerCount != 0.0f;
    if (mousePitchOn)
    {
        const RAWINPUTDEVICE mouse{0x01, 0x02, RIDEV_INPUTSINK, window.Hwnd()};
        if (!RegisterRawInputDevices(&mouse, 1, sizeof(mouse)))
        {
            OutputDebugStringA("HaloOverlay: raw mouse input unavailable, using the fixed view pitch\n");
        }
    }
    Stats stats;
    stats.on = statsOn;

    CoInitGuard coInit;
    Microsoft::WRL::ComPtr<IWICImagingFactory> wic;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&wic))) || !wic)
    {
        MessageBoxW(nullptr, L"Windows Imaging Component is unavailable; cannot load the halo icons.",
            L"SoundCompass Halo", MB_ICONERROR);
        return 1;
    }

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
    float mousePitch = 0.0f;   // estimated game camera pitch, + = looking up
    std::optional<long> lastAbsoluteY;  // remote desktop tools report absolute positions instead of moves
    bool senderPitch = false;  // the UE sender's cam_pitch is exact, so it wins over the mouse estimate
    float targetPitch = config.viewPitchDegrees;  // equals ViewPitchForCamera(0) while the mouse estimate is level
    params.vehicleIcon = config.vehicleIcon;
    params.palette = config.palette;

    halo::SceneConfig sceneConfig;
    sceneConfig.srcFilter = config.src;
    sceneConfig.maxMarkers = config.maxMarkers;
    sceneConfig.stereoMode = config.stereoMode;
    sceneConfig.importantOnly = config.importantOnly;
    sceneConfig.minImportance = config.minImportance;
    halo::Scene scene(sceneConfig);
    bool labels = false;
    bool visible = true;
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
            if (msg.message == WM_QUIT)
            {
                return 0;
            }
            if (msg.message == WM_HOTKEY && msg.wParam == kQuit) { DestroyWindow(window.Hwnd()); }
            if (msg.message == WM_HOTKEY && msg.wParam == kLabels) { labels = !labels; drawnIdle = false; }
            if (msg.message == WM_HOTKEY && msg.wParam == kToggle) { visible = !visible; drawnIdle = false; }
            if (msg.message == WM_HOTKEY && msg.wParam == kMode) { scene.SetImportantOnly(!scene.ImportantOnly()); drawnIdle = false; }
            if (msg.message == WM_HOTKEY && msg.wParam == kRecenter && mousePitchOn && !senderPitch)
            {
                mousePitch = 0.0f;
                targetPitch = halo::geom::ViewPitchForCamera(mousePitch, config.viewPitchDegrees);
            }
            if (msg.message == WM_INPUT && mousePitchOn && !senderPitch)
            {
                RAWINPUT input;
                UINT size = sizeof(input);
                if (GetRawInputData(reinterpret_cast<HRAWINPUT>(msg.lParam), RID_INPUT, &input, &size, sizeof(RAWINPUTHEADER)) != static_cast<UINT>(-1) &&
                    input.header.dwType == RIM_TYPEMOUSE)
                {
                    const RAWMOUSE& mouse = input.data.mouse;
                    long dy = mouse.lLastY;
                    if (mouse.usFlags & MOUSE_MOVE_ABSOLUTE)
                    {
                        const int height = GetSystemMetrics((mouse.usFlags & MOUSE_VIRTUAL_DESKTOP) ? SM_CYVIRTUALSCREEN : SM_CYSCREEN);
                        dy = halo::geom::AbsoluteMouseDy(mouse.lLastY, height, lastAbsoluteY);
                    }
                    if (dy != 0 && (!config.mousePitchHiddenCursorOnly || CursorHidden()))
                    {
                        mousePitch = halo::geom::MousePitch(mousePitch, dy, config.mousePitchDegreesPerCount);
                        targetPitch = halo::geom::ViewPitchForCamera(mousePitch, config.viewPitchDegrees);
                    }
                }
            }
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
            if (auto message = halo::ParseMessage(datagram))
            {
                if (message->camPitch)
                {
                    senderPitch = true;
                    targetPitch = halo::geom::ViewPitchForCamera(*message->camPitch, config.viewPitchDegrees);
                }
                scene.Apply(*message, now);
            }
        }
        // Drop tracks whose fade ended even when the sender has gone quiet.
        scene.Tick(now);

        const bool idle = !visible || (scene.Idle(now) && std::abs(params.pitchDegrees - targetPitch) < 0.01f);
        // DPI changes and monitor resizes arrive asynchronously: re-read both every frame.
        params.sizePixels = window.SizePixels();
        params.dpiScale = static_cast<float>(GetDpiForWindow(window.Hwnd())) / 96.0f;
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
            const double frameSeconds = lastFrame < 0.0 ? 1.0 : now - lastFrame;
            params.pitchDegrees = halo::geom::EaseViewPitch(params.pitchDegrees, targetPitch, frameSeconds);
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
            if (visible) { painter->Paint(scene.Snapshot(now), params); }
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
