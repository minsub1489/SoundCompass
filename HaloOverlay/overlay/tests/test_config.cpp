#include "Check.h"
#include "Config.h"
#include "OverlayWindow.h"

#include <fstream>

using namespace halo;

static std::filesystem::path Temp(const char* name, const char* content)
{
    const auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream(path) << content;
    return path;
}

static void missing_file_defaults()
{
    const Config c = LoadConfig(std::filesystem::temp_directory_path() / "halo_no_such_config.json");
    CHECK(c.port == 47800);
    CHECK(c.monitor == 0);
    CHECK(c.viewPitchDegrees == 30.0f);
    CHECK(c.src == "model");
    CHECK(c.maxMarkers == 6);
    CHECK(c.labelsHotkey == "Ctrl+Alt+L" && c.quitHotkey == "Ctrl+Alt+Q");
}

static void broken_file_defaults()
{
    const Config c = LoadConfig(Temp("halo_broken_config.json", "{"));
    CHECK(c.port == 47800 && c.monitor == 0);
}

static void partial_file_merges()
{
    const Config c = LoadConfig(Temp("halo_partial_config.json", R"({"port": 47900, "src": "ue"})"));
    CHECK(c.port == 47900);
    CHECK(c.src == "ue");
    CHECK(c.monitor == 0 && c.viewPitchDegrees == 30.0f);
}

static void wrong_type_keeps_default()
{
    const Config c = LoadConfig(Temp("halo_typed_config.json", R"({"port": "x", "monitor": 2})"));
    CHECK(c.port == 47800);
    CHECK(c.monitor == 2);
}

static void invalid_port_falls_back()
{
    std::string problems;
    CHECK(LoadConfig(Temp("halo_port_low.json", R"({"port": 0})"), &problems).port == 47800);
    CHECK(!problems.empty() && problems.find("port") != std::string::npos);
    problems.clear();
    CHECK(LoadConfig(Temp("halo_port_high.json", R"({"port": 70000})"), &problems).port == 47800);
    CHECK(!problems.empty());
    problems.clear();
    CHECK(LoadConfig(Temp("halo_port_ok.json", R"({"port": 65535})"), &problems).port == 65535);
    CHECK(problems.empty());
}

static void invalid_monitor_and_pitch_fall_back()
{
    std::string problems;
    const Config c = LoadConfig(Temp("halo_monitor_pitch.json",
        R"({"monitor": -1, "view_pitch_degrees": 200})"), &problems);
    CHECK(c.monitor == 0 && c.viewPitchDegrees == 30.0f);
    CHECK(problems.find("monitor") != std::string::npos);
    CHECK(problems.find("view_pitch_degrees") != std::string::npos);

    problems.clear();
    const Config edge = LoadConfig(Temp("halo_pitch_edge.json", R"({"monitor": 3, "view_pitch_degrees": 85})"), &problems);
    CHECK(edge.monitor == 3 && edge.viewPitchDegrees == 85.0f && problems.empty());
}

static void vehicle_icon_parses()
{
    std::string problems;
    CHECK(LoadConfig(Temp("halo_vehicle_wheel.json", R"({"vehicle_icon": "wheel"})"), &problems).vehicleIcon ==
        VehicleIcon::Wheel);
    CHECK(problems.empty());
    problems.clear();
    CHECK(LoadConfig(Temp("halo_vehicle_airplane.json", R"({"vehicle_icon": "airplane"})"), &problems).vehicleIcon ==
        VehicleIcon::Airplane);
    CHECK(problems.empty());
    problems.clear();
    CHECK(LoadConfig(Temp("halo_vehicle_bad.json", R"({"vehicle_icon": "boat"})"), &problems).vehicleIcon ==
        VehicleIcon::Wheel);
    CHECK(problems.find("vehicle_icon") != std::string::npos);
}

static void invalid_hotkeys_fall_back()
{
    std::string problems;
    const Config c = LoadConfig(Temp("halo_bad_hotkeys.json",
        R"({"labels_hotkey": "Banana", "quit_hotkey": "Ctrl+"})"), &problems);
    CHECK(c.labelsHotkey == "Ctrl+Alt+L" && c.quitHotkey == "Ctrl+Alt+Q");
    CHECK(problems.find("labels_hotkey") != std::string::npos);
    const Config mouse = LoadConfig(Temp("halo_bad_mouse.json",
        R"({"recenter_hotkey": "Nope+", "mouse_pitch_degrees_per_count": 5})"));
    CHECK(mouse.recenterHotkey == "Ctrl+Alt+C" && mouse.mousePitchDegreesPerCount == 0.022f);
    CHECK(mouse.mousePitchHiddenCursorOnly);
    CHECK(!LoadConfig(Temp("halo_mouse_any.json", R"({"mouse_pitch_hidden_cursor_only": false})")).mousePitchHiddenCursorOnly);
    CHECK(problems.find("quit_hotkey") != std::string::npos);
}

static void hotkey_parse()
{
    UINT mods = 0, vk = 0;
    CHECK(ParseHotkey("Ctrl+Alt+L", mods, vk));
    CHECK(mods == (MOD_CONTROL | MOD_ALT) && vk == 'L');
    CHECK(ParseHotkey("Ctrl+Shift+F9", mods, vk));
    CHECK(mods == (MOD_CONTROL | MOD_SHIFT) && vk == VK_F9);
    CHECK(!ParseHotkey("Banana", mods, vk));
    CHECK(!ParseHotkey("Ctrl+", mods, vk));
    CHECK(!ParseHotkey("Ctrl+L+M", mods, vk)); // one key per hotkey
    CHECK(!ParseHotkey("F1x", mods, vk));     // trailing junk is not a function key
    CHECK(ParseHotkey("F24", mods, vk) && vk == VK_F24);
}

static void hotkey_registration_reports_conflicts()
{
    CHECK(RegisterHotkeyText(nullptr, 101, "Ctrl+Alt+Shift+F23"));
    CHECK(!RegisterHotkeyText(nullptr, 102, "Ctrl+Alt+Shift+F23")); // taken: the caller must be told
    CHECK(!RegisterHotkeyText(nullptr, 103, "Banana"));
    UnregisterHotKey(nullptr, 101);
}

static void invalid_port_and_pitch_keep_defaults()
{
    const Config zeroPort = LoadConfig(Temp("halo_zero_port.json", R"({"port": 0, "view_pitch_degrees": -5.0})"));
    CHECK(zeroPort.port == 47800);
    CHECK(zeroPort.viewPitchDegrees == 30.0f);

    const Config highPort = LoadConfig(Temp("halo_high_port.json", R"({"port": 70000, "view_pitch_degrees": 95.0})"));
    CHECK(highPort.port == 47800);
    CHECK(highPort.viewPitchDegrees == 30.0f);
}

static void multi_monitor_selection()
{
    MonitorSet set;
    set.hasPrimary = true;
    set.primary = RECT{0, 0, 1920, 1080};
    set.others = {RECT{-1920, 0, 0, 1080}, RECT{1920, 0, 3840, 1080}};

    const RECT r0 = PickMonitorRect(set, 0);
    const RECT r1 = PickMonitorRect(set, 1);
    const RECT r2 = PickMonitorRect(set, 2);
    const RECT rBad = PickMonitorRect(set, 99);
    CHECK(r0.left == 0 && r1.left == -1920 && r2.left == 1920 && rBad.left == 0);
}

static void max_markers_config_and_validation()
{
    const Config valid = LoadConfig(Temp("halo_max_markers_ok.json", R"({"max_markers": 8})"));
    CHECK(valid.maxMarkers == 8);
    const Config tooLow = LoadConfig(Temp("halo_max_markers_low.json", R"({"max_markers": 0})"));
    CHECK(tooLow.maxMarkers == 6);
    const Config tooHigh = LoadConfig(Temp("halo_max_markers_high.json", R"({"max_markers": 17})"));
    CHECK(tooHigh.maxMarkers == 6);
}

static void new_options_parse_and_validate()
{
    std::string problems;
    const Config c = LoadConfig(Temp("halo_new_opts.json",
        R"({"toggle_hotkey":"Ctrl+Alt+V","mode_hotkey":"Ctrl+Alt+B","stereo_mode":"left_right","palette":"deuteranopia","important_only":true,"min_importance":0.6})"),
        &problems);
    CHECK(problems.empty());
    CHECK(c.toggleHotkey == "Ctrl+Alt+V" && c.modeHotkey == "Ctrl+Alt+B");
    CHECK(c.stereoMode == StereoMode::LeftRightOnly);
    CHECK(c.palette == Palette::Deuteranopia);
    CHECK(c.importantOnly && Near(c.minImportance, 0.6));

    problems.clear();
    const Config bad = LoadConfig(Temp("halo_new_opts_bad.json",
        R"({"stereo_mode":"mono","palette":"neon","min_importance":2.5,"toggle_hotkey":"Nope"})"), &problems);
    CHECK(bad.stereoMode == StereoMode::Mirror && bad.palette == Palette::Default);
    CHECK(Near(bad.minImportance, 0.50) && bad.toggleHotkey == "Ctrl+Alt+V");
    CHECK(problems.find("stereo_mode") != std::string::npos);
    CHECK(problems.find("palette") != std::string::npos);
    CHECK(problems.find("min_importance") != std::string::npos);
}

int main()
{
    RUN(missing_file_defaults);
    RUN(broken_file_defaults);
    RUN(partial_file_merges);
    RUN(wrong_type_keeps_default);
    RUN(invalid_port_falls_back);
    RUN(invalid_monitor_and_pitch_fall_back);
    RUN(vehicle_icon_parses);
    RUN(invalid_hotkeys_fall_back);
    RUN(hotkey_parse);
    RUN(hotkey_registration_reports_conflicts);
    RUN(invalid_port_and_pitch_keep_defaults);
    RUN(multi_monitor_selection);
    RUN(max_markers_config_and_validation);
    RUN(new_options_parse_and_validate);
    return g_failures;
}
