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
    CHECK(c.maxMarkers == 4);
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

static void hotkey_parse()
{
    UINT mods = 0, vk = 0;
    CHECK(ParseHotkey("Ctrl+Alt+L", mods, vk));
    CHECK(mods == (MOD_CONTROL | MOD_ALT) && vk == 'L');
    CHECK(ParseHotkey("Ctrl+Shift+F9", mods, vk));
    CHECK(mods == (MOD_CONTROL | MOD_SHIFT) && vk == VK_F9);
    CHECK(!ParseHotkey("Banana", mods, vk));
    CHECK(!ParseHotkey("Ctrl+", mods, vk));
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
    const Config valid = LoadConfig(Temp("halo_max_markers_ok.json", R"({"max_markers": 6})"));
    CHECK(valid.maxMarkers == 6);
    const Config tooLow = LoadConfig(Temp("halo_max_markers_low.json", R"({"max_markers": 0})"));
    CHECK(tooLow.maxMarkers == 4);
    const Config tooHigh = LoadConfig(Temp("halo_max_markers_high.json", R"({"max_markers": 17})"));
    CHECK(tooHigh.maxMarkers == 4);
}

int main()
{
    RUN(missing_file_defaults);
    RUN(broken_file_defaults);
    RUN(partial_file_merges);
    RUN(wrong_type_keeps_default);
    RUN(hotkey_parse);
    RUN(hotkey_registration_reports_conflicts);
    RUN(invalid_port_and_pitch_keep_defaults);
    RUN(multi_monitor_selection);
    RUN(max_markers_config_and_validation);
    return g_failures;
}
