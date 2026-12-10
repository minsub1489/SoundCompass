#include "Protocol.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

#include <nlohmann/json.hpp>

#include "HaloMath.h"

namespace halo
{
namespace
{
using nlohmann::json;

constexpr std::array<std::string_view, 16> kClasses = {
    "Alarm", "Dog", "Door", "Explosion", "Fire", "Footstep", "GlassBreak", "Gunshot",
    "Impact", "Item", "Reload", "Throwable", "Vehicle", "Voice", "Other", "Unknown"};

// Required finite number; false when missing, not a number, or overflows float.
bool ReadNumber(const json& object, const char* key, float& out)
{
    const auto it = object.find(key);
    if (it == object.end() || !it->is_number()) { return false; }
    const float value = it->get<float>();
    if (!std::isfinite(value)) { return false; }
    out = value;
    return true;
}

// Optional finite number: absent or null is fine, anything else must be a finite number.
bool ReadOptional(const json& object, const char* key, std::optional<float>& out)
{
    const auto it = object.find(key);
    if (it == object.end() || it->is_null()) { out.reset(); return true; }
    if (!it->is_number()) { return false; }
    const float value = it->get<float>();
    if (!std::isfinite(value)) { return false; }
    out = value;
    return true;
}

bool ReadBin(const json& object, std::optional<DistBin>& out)
{
    const auto it = object.find("dist_bin");
    if (it == object.end() || it->is_null()) { out.reset(); return true; }
    if (!it->is_string()) { return false; }
    const std::string& text = it->get_ref<const std::string&>();
    if (text == "near") { out = DistBin::Near; }
    else if (text == "mid") { out = DistBin::Mid; }
    else if (text == "far") { out = DistBin::Far; }
    else { return false; }
    return true;
}

bool ReadOptionalBool(const json& object, const char* key, bool& out)
{
    const auto it = object.find(key);
    if (it == object.end() || it->is_null()) { out = false; return true; }
    if (!it->is_boolean()) { return false; }
    out = it->get<bool>();
    return true;
}

// Track ids fit an int; a wider JSON integer must not truncate and collide with another sound.
bool ReadId(const json& id, int& out)
{
    if (id.is_number_unsigned())
    {
        const auto value = id.get<std::uint64_t>();
        if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) { return false; }
        out = static_cast<int>(value);
        return true;
    }
    if (!id.is_number_integer()) { return false; }
    const auto value = id.get<std::int64_t>();
    if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max()) { return false; }
    out = static_cast<int>(value);
    return true;
}

// Exactly the integer 1: a 64-bit value must not truncate to 1 through get<int>().
bool IsVersionOne(const json& v)
{
    if (v.is_number_unsigned()) { return v.get<std::uint64_t>() == 1; }
    if (v.is_number_integer()) { return v.get<std::int64_t>() == 1; }
    return false;
}
std::optional<Event> ReadEvent(const json& object)
{
    if (!object.is_object()) { return std::nullopt; }
    Event event;
    const auto id = object.find("id");
    const auto cls = object.find("cls");
    if (id == object.end() || cls == object.end() || !cls->is_string() || !ReadId(*id, event.id)) { return std::nullopt; }
    event.cls = cls->get<std::string>();
    if (!IsKnownClass(event.cls)) { return std::nullopt; }
    if (!ReadNumber(object, "conf", event.conf) || !ReadNumber(object, "az", event.az) ||
        !ReadNumber(object, "fb", event.fb) || !ReadNumber(object, "level", event.level)) { return std::nullopt; }
    if (!std::isfinite(event.conf) || !std::isfinite(event.az) || !std::isfinite(event.fb) || !std::isfinite(event.level))
    {
        return std::nullopt;
    }
    if (!ReadOptional(object, "dist_m", event.distM) || !ReadOptional(object, "elev_m", event.elevM) ||
        !ReadBin(object, event.distBin) || !ReadOptionalBool(object, "pending", event.pending) ||
        !ReadOptional(object, "muffled", event.muffled)) { return std::nullopt; }
    if (event.distM && (!std::isfinite(*event.distM) || *event.distM < 0.0f)) { return std::nullopt; }
    if (event.elevM && !std::isfinite(*event.elevM)) { return std::nullopt; }
    if (event.muffled)
    {
        if (!std::isfinite(*event.muffled)) { return std::nullopt; }
        *event.muffled = std::clamp(*event.muffled, 0.0f, 1.0f);
    }
    if (const auto stage = object.find("stage"); stage != object.end() && !stage->is_null())
    {
        if (!stage->is_string()) { return std::nullopt; }
        const std::string& text = stage->get_ref<const std::string&>();
        if (text == "direction") { event.stage = EventStage::Direction; }
        else if (text == "classified") { event.stage = EventStage::Classified; }
        else { return std::nullopt; }
    }
    else if (event.cls == "Unknown" || event.pending)
    {
        event.stage = EventStage::Direction;
    }

    // Wire values are normalized here so the rest of the overlay never has to defend against them.
    event.az = static_cast<float>(AngleDiff(event.az, 0.0));
    event.conf = std::clamp(event.conf, 0.0f, 1.0f);
    event.fb = std::clamp(event.fb, 0.0f, 1.0f);
    event.level = std::clamp(event.level, 0.0f, 1.0f);
    return event;
}
}

bool IsKnownClass(std::string_view cls)
{
    for (std::string_view known : kClasses)
    {
        if (known == cls) { return true; }
    }
    return false;
}

std::optional<Message> ParseMessage(std::string_view text)
{
    const json root = json::parse(text, nullptr, false);
    if (root.is_discarded() || !root.is_object()) { return std::nullopt; }
    const auto v = root.find("v");
    const auto src = root.find("src");
    const auto mode = root.find("mode");
    const auto t = root.find("t");
    const auto events = root.find("events");
    if (v == root.end() || !IsVersionOne(*v)) { return std::nullopt; }
    if (src == root.end() || !src->is_string() || mode == root.end() || !mode->is_string()) { return std::nullopt; }
    if (t == root.end() || !t->is_number() || events == root.end() || !events->is_array()) { return std::nullopt; }
    const double timestamp = t->get<double>();
    if (!std::isfinite(timestamp)) { return std::nullopt; }

    Message message;
    message.src = src->get<std::string>();
    message.mode = mode->get<std::string>();
    message.t = timestamp;
    // A bad cam_pitch only loses the tilt, not the sounds.
    if (!ReadOptional(root, "cam_pitch", message.camPitch)) { message.camPitch.reset(); }
    for (const json& item : *events)
    {
        if (message.events.size() >= kMaxEvents) { break; }
        if (auto event = ReadEvent(item)) { message.events.push_back(std::move(*event)); }
    }
    return message;
}
}
