#pragma once

#include <filesystem>
#include <string>
#include <string_view>

#include <windows.h>

#include "Classes.h"
#include "Scene.h"

namespace halo
{
struct Config
{
    int port = 47800;
    int monitor = 0;
    std::string labelsHotkey = "Ctrl+Alt+L";
    std::string quitHotkey = "Ctrl+Alt+Q";
    std::string toggleHotkey = "Ctrl+Alt+V";
    std::string modeHotkey = "Ctrl+Alt+B";
    std::string recenterHotkey = "Ctrl+Alt+C";
    float mousePitchDegreesPerCount = 0.022f;  // 0 = fixed view_pitch_degrees, negative = inverted mouse
    bool mousePitchHiddenCursorOnly = true;    // false: desktop mouse moves tilt the ring too (testing without a game)
    float viewPitchDegrees = 30.0f;
    std::string src = "model";
    int maxMarkers = 6;
    VehicleIcon vehicleIcon = VehicleIcon::Wheel;
    StereoMode stereoMode = StereoMode::Mirror;
    Palette palette = Palette::Default;
    bool importantOnly = false;
    float minImportance = 0.50f;
};

/**
 * Defaults for a missing file; a broken file, a wrongly typed key or an out-of-range value also falls
 * back per key. Problems are reported via OutputDebugString and appended to `problems` when non-null.
 */
Config LoadConfig(const std::filesystem::path& path, std::string* problems = nullptr);

/** "Ctrl+Alt+L" -> MOD_CONTROL | MOD_ALT, 'L'. Accepts Ctrl, Alt, Shift, Win, A-Z, 0-9, F1-F24. */
bool ParseHotkey(std::string_view text, UINT& modifiers, UINT& vk);

/** Global hotkey from config text; false when the text is invalid or another program already holds the key. */
bool RegisterHotkeyText(HWND hwnd, int id, std::string_view text);
}
