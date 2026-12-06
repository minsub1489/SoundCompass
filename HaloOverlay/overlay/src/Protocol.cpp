#include "Protocol.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

#include <nlohmann/json.hpp>

namespace halo
{
namespace
{
using nlohmann::json;

constexpr std::array<std::string_view, 15> kClasses = {
    "Alarm", "Dog", "Door", "Explosion", "Fire", "Footstep", "GlassBreak", "Gunshot",
    "Impact", "Item", "Reload", "Throwable", "Vehicle", "Voice", "Other"};

bool ReadInt32(const json& object, const char* key, int& out)
{
    const auto it = object.find(key);
    if (it == object.end() || !it->is_number_integer()) { return false; }
    if (it->is_number_unsigned())
    {
        const auto value = it->get<std::uint64_t>();
        if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) { return false; }
        out = static_cast<int>(value);
        return true;
    }
    const auto value = it->get<std::int64_t>();
    if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max()) { return false; }
    out = static_cast<int>(value);
    return true;
}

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

std::optional<Event> ReadEvent(const json& object)
{
    if (!object.is_object()) { return std::nullopt; }
    Event event;
    const auto cls = object.find("cls");
    if (!ReadInt32(object, "id", event.id) || cls == object.end() || !cls->is_string()) { return std::nullopt; }
    event.cls = cls->get<std::string>();
    if (!IsKnownClass(event.cls)) { return std::nullopt; }
    if (!ReadNumber(object, "conf", event.conf) || !ReadNumber(object, "az", event.az) ||
        !ReadNumber(object, "fb", event.fb) || !ReadNumber(object, "level", event.level)) { return std::nullopt; }
    if (!ReadOptional(object, "dist_m", event.distM) || !ReadOptional(object, "elev_m", event.elevM) ||
        !ReadBin(object, event.distBin) || !ReadOptionalBool(object, "pending", event.pending)) { return std::nullopt; }
    if (event.distM && *event.distM < 0.0f) { return std::nullopt; }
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
    int version = 0;
    const auto src = root.find("src");
    const auto mode = root.find("mode");
    const auto t = root.find("t");
    const auto events = root.find("events");
    if (!ReadInt32(root, "v", version) || version != 1) { return std::nullopt; }
    if (src == root.end() || !src->is_string() || mode == root.end() || !mode->is_string()) { return std::nullopt; }
    if (t == root.end() || !t->is_number() || events == root.end() || !events->is_array()) { return std::nullopt; }
    const double timestamp = t->get<double>();
    if (!std::isfinite(timestamp)) { return std::nullopt; }

    Message message;
    message.src = src->get<std::string>();
    message.mode = mode->get<std::string>();
    message.t = timestamp;
    for (const json& item : *events)
    {
        if (auto event = ReadEvent(item)) { message.events.push_back(std::move(*event)); }
    }
    return message;
}
}
