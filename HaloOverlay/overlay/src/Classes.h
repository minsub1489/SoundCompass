#pragma once

#include <string_view>

namespace halo
{
/**
 * Look per sound class. Colours carried over from SoundHaloWidget.cpp CategoryColor (Voice = Conversation,
 * Alarm = Alert, Throwable = Throw); new classes reuse the in-game noise hues, none in the red family,
 * which stays Gunshot's. Importance follows DefaultGame.ini CategoryImportance.
 */
/** Color palette presets including Okabe-Ito / colorblind-safe mappings for accessibility. */
enum class Palette { Default, Deuteranopia, Protanopia, Tritanopia, HighContrast };

struct ClassStyle
{
    float r, g, b;
    const wchar_t* icon;    // file stem in icons/, nullptr = procedural wave, L"!" = drawn exclamation mark
    float baseImportance;
};

inline const ClassStyle& StyleOf(std::string_view cls)
{
    struct Entry { std::string_view name; ClassStyle style; };
    static const Entry table[] = {
        {"Gunshot", {1.00f, 0.25f, 0.20f, L"Bullet", 0.95f}},
        {"Explosion", {1.00f, 0.64f, 0.12f, L"Grenade", 1.00f}},
        {"Footstep", {0.25f, 0.90f, 0.54f, L"Footprint", 0.75f}},
        {"Door", {0.35f, 0.65f, 1.00f, L"Door", 0.55f}},
        {"Voice", {0.80f, 0.50f, 1.00f, L"Voice", 0.70f}},
        {"Alarm", {1.00f, 0.92f, 0.20f, L"!", 0.90f}},
        {"GlassBreak", {0.90f, 0.95f, 1.00f, L"GlassBreak", 0.80f}},
        {"Throwable", {0.72f, 0.52f, 0.32f, L"Throw", 0.60f}},
        {"Reload", {0.60f, 0.55f, 1.00f, L"Reload", 0.85f}},
        {"Vehicle", {0.70f, 0.95f, 0.25f, L"Wheel", 0.50f}},
        {"Dog", {1.00f, 0.75f, 0.55f, L"Dog", 0.50f}},
        {"Fire", {1.00f, 0.45f, 0.78f, L"Fire", 0.45f}},
        {"Impact", {0.70f, 0.75f, 0.80f, L"Impact", 0.45f}},
        {"Item", {0.40f, 1.00f, 0.85f, L"Item", 0.40f}},
        {"Unknown", {0.82f, 0.90f, 0.98f, L"Unknown", 0.65f}},
    };
    static const ClassStyle other{0.25f, 0.83f, 0.90f, nullptr, 0.35f};
    for (const Entry& entry : table)
    {
        if (entry.name == cls) { return entry.style; }
    }
    return other;
}

inline ClassStyle StyleOf(std::string_view cls, Palette palette)
{
    ClassStyle base = StyleOf(cls);
    if (palette == Palette::Default || cls == "Unknown") { return base; }
    if (palette == Palette::Deuteranopia || palette == Palette::Protanopia)
    {
        // Okabe-Ito inspired red-green safe hues: vermilion/orange vs sky-blue/cyan vs yellow vs magenta.
        if (cls == "Gunshot") { base.r = 0.84f; base.g = 0.37f; base.b = 0.00f; }
        else if (cls == "Explosion") { base.r = 0.90f; base.g = 0.62f; base.b = 0.00f; }
        else if (cls == "Footstep") { base.r = 0.34f; base.g = 0.71f; base.b = 0.91f; }
        else if (cls == "Door") { base.r = 0.00f; base.g = 0.45f; base.b = 0.70f; }
        else if (cls == "Vehicle") { base.r = 0.94f; base.g = 0.89f; base.b = 0.26f; }
        else if (cls == "Voice" || cls == "Reload") { base.r = 0.80f; base.g = 0.47f; base.b = 0.65f; }
        else if (cls == "Item") { base.r = 0.00f; base.g = 0.62f; base.b = 0.45f; }
    }
    else if (palette == Palette::Tritanopia)
    {
        // Blue-yellow safe: strong red/crimson vs teal/cyan vs warm pink.
        if (cls == "Gunshot") { base.r = 0.95f; base.g = 0.18f; base.b = 0.24f; }
        else if (cls == "Explosion") { base.r = 1.00f; base.g = 0.45f; base.b = 0.38f; }
        else if (cls == "Footstep") { base.r = 0.12f; base.g = 0.78f; base.b = 0.82f; }
        else if (cls == "Alarm") { base.r = 1.00f; base.g = 0.60f; base.b = 0.72f; }
        else if (cls == "Door") { base.r = 0.20f; base.g = 0.55f; base.b = 0.65f; }
    }
    else if (palette == Palette::HighContrast)
    {
        if (cls == "Gunshot" || cls == "Explosion") { base.r = 1.00f; base.g = 0.20f; base.b = 0.10f; }
        else if (cls == "Footstep" || cls == "Door") { base.r = 0.10f; base.g = 1.00f; base.b = 0.95f; }
        else if (cls == "Alarm" || cls == "Reload") { base.r = 1.00f; base.g = 0.95f; base.b = 0.10f; }
        else { base.r = 0.95f; base.g = 0.95f; base.b = 1.00f; }
    }
    return base;
}

/** The Vehicle class has two icons in the team's set; the config picks one. */
enum class VehicleIcon { Wheel, Airplane };

inline const wchar_t* VehicleIconFile(VehicleIcon icon)
{
    return icon == VehicleIcon::Airplane ? L"Airplane" : L"Wheel";
}

inline const wchar_t* IconFor(std::string_view cls, VehicleIcon vehicle)
{
    return cls == "Vehicle" ? VehicleIconFile(vehicle) : StyleOf(cls).icon;
}
}
