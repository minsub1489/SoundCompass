#include "Config.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>

#include <nlohmann/json.hpp>

namespace halo
{
namespace
{
constexpr int kMinPort = 1, kMaxPort = 65535;
constexpr int kMaxMonitorIndex = 15;
constexpr float kMinPitch = 5.0f, kMaxPitch = 85.0f;

void Report(const std::string& text, std::string* problems)
{
    OutputDebugStringA(("HaloOverlay config: " + text + "\n").c_str());
    if (problems) { *problems += text + "\n"; }
}

template <typename T>
void Read(const nlohmann::json& root, const char* key, T& out, std::string* problems)
{
    const auto it = root.find(key);
    if (it == root.end()) { return; }
    try { out = it->get<T>(); }
    catch (const nlohmann::json::exception&) { Report(std::string("wrong type for ") + key + ", using the default", problems); }
}
}

Config LoadConfig(const std::filesystem::path& path, std::string* problems)
{
    Config config;
    std::ifstream file(path);
    if (!file) { return config; }
    std::stringstream text;
    text << file.rdbuf();
    const nlohmann::json root = nlohmann::json::parse(text.str(), nullptr, false);
    if (root.is_discarded() || !root.is_object())
    {
        Report("cannot parse " + path.string() + ", using defaults", problems);
        return config;
    }
    Read(root, "port", config.port, problems);
    Read(root, "monitor", config.monitor, problems);
    Read(root, "labels_hotkey", config.labelsHotkey, problems);
    Read(root, "quit_hotkey", config.quitHotkey, problems);
    Read(root, "toggle_hotkey", config.toggleHotkey, problems);
    Read(root, "mode_hotkey", config.modeHotkey, problems);
    Read(root, "view_pitch_degrees", config.viewPitchDegrees, problems);
    Read(root, "recenter_hotkey", config.recenterHotkey, problems);
    Read(root, "mouse_pitch_degrees_per_count", config.mousePitchDegreesPerCount, problems);
    Read(root, "mouse_pitch_hidden_cursor_only", config.mousePitchHiddenCursorOnly, problems);
    if (!std::isfinite(config.mousePitchDegreesPerCount) || std::abs(config.mousePitchDegreesPerCount) > 1.0f)
    {
        Report("mouse_pitch_degrees_per_count is outside -1..1, using 0.022", problems);
        config.mousePitchDegreesPerCount = 0.022f;
    }
    Read(root, "src", config.src, problems);
    Read(root, "max_markers", config.maxMarkers, problems);
    if (config.maxMarkers < 1 || config.maxMarkers > 16)
    {
        Report("max_markers out of range 1..16, using 6", problems);
        config.maxMarkers = 6;
    }
    Read(root, "important_only", config.importantOnly, problems);
    Read(root, "min_importance", config.minImportance, problems);
    std::string vehicleIcon = "wheel";
    Read(root, "vehicle_icon", vehicleIcon, problems);
    if (vehicleIcon == "airplane") { config.vehicleIcon = VehicleIcon::Airplane; }
    else if (vehicleIcon == "wheel") { config.vehicleIcon = VehicleIcon::Wheel; }
    else
    {
        Report("vehicle_icon \"" + vehicleIcon + "\" is not wheel or airplane, using wheel", problems);
        config.vehicleIcon = VehicleIcon::Wheel;
    }

    std::string stereoMode = "mirror";
    Read(root, "stereo_mode", stereoMode, problems);
    if (stereoMode == "left_right") { config.stereoMode = StereoMode::LeftRightOnly; }
    else if (stereoMode == "mirror") { config.stereoMode = StereoMode::Mirror; }
    else
    {
        Report("stereo_mode \"" + stereoMode + "\" is not mirror or left_right, using mirror", problems);
        config.stereoMode = StereoMode::Mirror;
    }

    std::string palette = "default";
    Read(root, "palette", palette, problems);
    if (palette == "default") { config.palette = Palette::Default; }
    else if (palette == "deuteranopia") { config.palette = Palette::Deuteranopia; }
    else if (palette == "protanopia") { config.palette = Palette::Protanopia; }
    else if (palette == "tritanopia") { config.palette = Palette::Tritanopia; }
    else if (palette == "high_contrast") { config.palette = Palette::HighContrast; }
    else
    {
        Report("palette \"" + palette + "\" is unknown, using default", problems);
        config.palette = Palette::Default;
    }

    if (!std::isfinite(config.minImportance) || config.minImportance < 0.0f || config.minImportance > 1.0f)
    {
        Report("min_importance is outside 0..1, using 0.50", problems);
        config.minImportance = 0.50f;
    }

    if (config.port < kMinPort || config.port > kMaxPort)
    {
        Report("port " + std::to_string(config.port) + " is outside " + std::to_string(kMinPort) + ".." +
            std::to_string(kMaxPort) + ", using 47800", problems);
        config.port = 47800;
    }
    if (config.monitor < 0 || config.monitor > kMaxMonitorIndex)
    {
        Report("monitor " + std::to_string(config.monitor) + " is outside 0.." + std::to_string(kMaxMonitorIndex) +
            ", using 0", problems);
        config.monitor = 0;
    }
    if (!std::isfinite(config.viewPitchDegrees) || config.viewPitchDegrees < kMinPitch || config.viewPitchDegrees > kMaxPitch)
    {
        Report("view_pitch_degrees is outside " + std::to_string(kMinPitch) + ".." + std::to_string(kMaxPitch) +
            ", using 30", problems);
        config.viewPitchDegrees = 30.0f;
    }
    UINT modifiers = 0, vk = 0;
    if (!ParseHotkey(config.labelsHotkey, modifiers, vk))
    {
        Report("labels_hotkey \"" + config.labelsHotkey + "\" is invalid, using Ctrl+Alt+L", problems);
        config.labelsHotkey = "Ctrl+Alt+L";
    }
    if (!ParseHotkey(config.quitHotkey, modifiers, vk))
    {
        Report("quit_hotkey \"" + config.quitHotkey + "\" is invalid, using Ctrl+Alt+Q", problems);
        config.quitHotkey = "Ctrl+Alt+Q";
    }
    if (!ParseHotkey(config.toggleHotkey, modifiers, vk))
    {
        Report("toggle_hotkey \"" + config.toggleHotkey + "\" is invalid, using Ctrl+Alt+V", problems);
        config.toggleHotkey = "Ctrl+Alt+V";
    }
    if (!ParseHotkey(config.modeHotkey, modifiers, vk))
    {
        Report("mode_hotkey \"" + config.modeHotkey + "\" is invalid, using Ctrl+Alt+B", problems);
        config.modeHotkey = "Ctrl+Alt+B";
    }
    if (!ParseHotkey(config.recenterHotkey, modifiers, vk))
    {
        Report("recenter_hotkey \"" + config.recenterHotkey + "\" is invalid, using Ctrl+Alt+C", problems);
        config.recenterHotkey = "Ctrl+Alt+C";
    }
    return config;
}

bool ParseHotkey(std::string_view text, UINT& modifiers, UINT& vk)
{
    UINT mods = 0;
    UINT key = 0;
    bool haveKey = false;
    size_t start = 0;
    while (start <= text.size())
    {
        const size_t end = std::min(text.find('+', start), text.size());
        std::string part(text.substr(start, end - start));
        for (char& c : part) { c = static_cast<char>(std::toupper(static_cast<unsigned char>(c))); }
        if (part == "CTRL") { mods |= MOD_CONTROL; }
        else if (part == "ALT") { mods |= MOD_ALT; }
        else if (part == "SHIFT") { mods |= MOD_SHIFT; }
        else if (part == "WIN") { mods |= MOD_WIN; }
        else if (part.size() == 1 && std::isalnum(static_cast<unsigned char>(part[0])))
        {
            if (haveKey) { return false; }
            key = static_cast<UINT>(part[0]);
            haveKey = true;
        }
        else if (part.size() >= 2 && part[0] == 'F')
        {
            if (haveKey) { return false; }
            const bool digits = std::all_of(part.begin() + 2, part.end(),
                [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; });
            if (!digits) { return false; }
            const int n = std::atoi(part.c_str() + 1);
            if (n < 1 || n > 24) { return false; }
            key = VK_F1 + static_cast<UINT>(n - 1);
            haveKey = true;
        }
        else { return false; }
        if (end == text.size()) { break; }
        start = end + 1;
    }
    if (!haveKey) { return false; }
    modifiers = mods;
    vk = key;
    return true;
}

bool RegisterHotkeyText(HWND hwnd, int id, std::string_view text)
{
    UINT mods = 0, vk = 0;
    return ParseHotkey(text, mods, vk) && RegisterHotKey(hwnd, id, mods | MOD_NOREPEAT, vk);
}
}
