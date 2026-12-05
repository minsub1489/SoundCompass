#include <fstream>
#include <string>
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
enum HotkeyId { kLabels = 1, kQuit = 2, kToggle = 3, kMode = 4 };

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
    wchar_t path[MAX_PATH];
    GetModuleFileNameW(nullptr, path, MAX_PATH);
    return std::filesystem::path(path).parent_path();
}

/** --stats: every 10 s, frames per second and CPU time of Painter::Paint appended to halo_stats.log. */
struct Stats
{
    bool on = false;
    double start = 0.0, paintSum = 0.0, paintMax = 0.0;
    int frames = 0;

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
        if (now - start >= 10.0) { Flush(now); }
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
    window.Begin();
    window.End();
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
    const halo::Config config = halo::LoadConfig(ExeDir() / "halo_overlay.json", &configProblems);
    const std::wstring arguments(commandLine);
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
        const std::wstring key(config.quitHotkey.begin(), config.quitHotkey.end());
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
    Stats stats;
    stats.on = statsOn;

    // WIC decodes the PNG icons. COM or WIC failing is fatal here: the caller must not reach a null factory.
    const HRESULT comResult = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    if (FAILED(comResult) && comResult != RPC_E_CHANGED_MODE)
    {
        MessageBoxW(nullptr, L"Cannot start COM (CoInitializeEx failed).", L"SoundCompass Halo", MB_ICONERROR);
        return 1;
    }
    Microsoft::WRL::ComPtr<IWICImagingFactory> wic;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&wic))) || !wic)
    {
        MessageBoxW(nullptr, L"Windows Imaging Component is unavailable; cannot load the halo icons.",
            L"SoundCompass Halo", MB_ICONERROR);
        if (SUCCEEDED(comResult)) { CoUninitialize(); }
        return 1;
    }
    halo::Painter painter(window.Begin(), wic.Get(), ExeDir() / "icons");
    window.End();
    halo::PaintParams params;
    params.sizePixels = window.SizePixels();
    params.pitchDegrees = config.viewPitchDegrees;
    params.vehicleIcon = config.vehicleIcon;
    params.palette = config.palette;
    params.dpiScale = static_cast<float>(GetDpiForWindow(window.Hwnd())) / 96.0f;

    halo::SceneConfig sceneConfig;
    sceneConfig.srcFilter = config.src;
    sceneConfig.stereoMode = config.stereoMode;
    sceneConfig.importantOnly = config.importantOnly;
    sceneConfig.minImportance = config.minImportance;
    halo::Scene scene(sceneConfig);
    bool labels = false;
    bool visible = true;
    bool drawnIdle = false;
    constexpr double kFramePeriod = 1.0 / 60.0;
    double lastFrame = -1.0;
    timeBeginPeriod(1); // 1 ms wait resolution for the frame pacing; ended by process exit
    for (;;)
    {
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE))
        {
            if (msg.message == WM_QUIT)
            {
                if (SUCCEEDED(comResult)) { CoUninitialize(); }
                return 0;
            }
            if (msg.message == WM_HOTKEY && msg.wParam == kQuit) { DestroyWindow(window.Hwnd()); }
            if (msg.message == WM_HOTKEY && msg.wParam == kLabels) { labels = !labels; drawnIdle = false; }
            if (msg.message == WM_HOTKEY && msg.wParam == kToggle) { visible = !visible; drawnIdle = false; }
            if (msg.message == WM_HOTKEY && msg.wParam == kMode) { scene.SetImportantOnly(!scene.ImportantOnly()); drawnIdle = false; }
            DispatchMessageW(&msg);
        }
        const double now = Now();
        for (const std::string& datagram : receiver.Drain())
        {
            if (auto message = halo::ParseMessage(datagram)) { scene.Apply(*message, now); }
        }
        // Drop tracks whose fade ended even when the sender has gone quiet.
        scene.Tick(now);

        const bool idle = !visible || scene.Idle(now);
        // DPI changes and monitor resizes arrive asynchronously: re-read both every frame.
        params.sizePixels = window.SizePixels();
        params.dpiScale = static_cast<float>(GetDpiForWindow(window.Hwnd())) / 96.0f;
        const double sinceFrame = now - lastFrame;
        if ((!idle || !drawnIdle) && sinceFrame < kFramePeriod)
        {
            // About 60 Hz whatever the monitor runs at (a 180 Hz monitor would triple the work next to a game).
            const HANDLE socketEvent = receiver.Event();
            const auto waitMs = static_cast<DWORD>((kFramePeriod - sinceFrame) * 1000.0);
            if (waitMs > 0) { MsgWaitForMultipleObjects(1, &socketEvent, FALSE, waitMs, QS_ALLINPUT); }
            continue;
        }
        if (!idle || !drawnIdle)
        {
            lastFrame = now;
            params.labels = labels;
            params.now = now;
            window.Begin();
            const double paintStart = Now();
            if (visible) { painter.Paint(scene.Snapshot(now), params); }
            const double paintSeconds = Now() - paintStart;
            window.End(); // blocks until vsync while sounds are visible
            stats.Frame(now, paintSeconds);
            drawnIdle = idle;
        }
        if (idle)
        {
            const HANDLE socketEvent = receiver.Event();
            MsgWaitForMultipleObjects(1, &socketEvent, FALSE, INFINITE, QS_ALLINPUT);
        }
    }
}
