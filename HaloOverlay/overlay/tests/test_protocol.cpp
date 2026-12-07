#include "Check.h"
#include "Protocol.h"

using namespace halo;

static_assert(kMaxEvents == 64);

static const char* kExample = R"({
  "v": 1, "src": "model", "mode": "stereo", "t": 1234.567,
  "events": [ { "id": 17, "cls": "Gunshot", "conf": 0.82, "az": 35.0, "fb": 0.2,
                "dist_m": null, "dist_bin": "mid", "dist_src": "level", "elev_m": null, "level": 0.7 } ]
})";

static void parses_full_event()
{
    const auto m = ParseMessage(kExample);
    CHECK(m.has_value());
    if (!m) { return; }
    CHECK(m->src == "model");
    CHECK(m->mode == "stereo");
    CHECK(Near(m->t, 1234.567));
    CHECK(m->events.size() == 1);
    if (m->events.size() != 1) { return; }
    const Event& e = m->events[0];
    CHECK(e.id == 17);
    CHECK(e.cls == "Gunshot");
    CHECK(e.az == 35.0f);
    CHECK(e.fb == 0.2f);
    CHECK(!e.distM);
    CHECK(e.distBin == DistBin::Mid);
    CHECK(!e.elevM);
    CHECK(e.level == 0.7f);
    CHECK(e.conf == 0.82f);
}

static void null_fields_are_empty()
{
    const auto m = ParseMessage(R"({"v":1,"src":"ue","mode":"ground_truth","t":0,
        "events":[{"id":1,"cls":"Door","conf":1,"az":0,"fb":1,"dist_m":3.5,"dist_bin":null,"elev_m":-1,"level":0.5}]})");
    CHECK(m && m->events.size() == 1);
    if (!m || m->events.empty()) { return; }
    CHECK(!m->events[0].distBin);
    CHECK(m->events[0].distM && *m->events[0].distM == 3.5f);
    CHECK(m->events[0].elevM && *m->events[0].elevM == -1.0f);
}

static void malformed_is_ignored()
{
    CHECK(!ParseMessage("{"));
    CHECK(!ParseMessage("[]"));
    CHECK(!ParseMessage(R"({"v":2,"src":"model","mode":"stereo","t":0,"events":[]})"));
    CHECK(!ParseMessage(R"({"v":1,"src":"model","mode":"stereo","t":0,"events":{}})"));
    const auto bad = ParseMessage(R"({"v":1,"src":"model","mode":"stereo","t":0,
        "events":[{"id":1,"cls":"Door","conf":1,"az":"left","fb":1,"level":0.5}]})");
    CHECK(bad && bad->events.empty()); // only the broken event is dropped
}

static void unknown_class_dropped()
{
    const auto m = ParseMessage(R"({"v":1,"src":"model","mode":"stereo","t":0,"events":[
        {"id":1,"cls":"Banana","conf":1,"az":0,"fb":0,"level":0.5},
        {"id":2,"cls":"Voice","conf":1,"az":10,"fb":0,"level":0.5}]})");
    CHECK(m && m->events.size() == 1 && m->events[0].cls == "Voice");
}

static void empty_events_ok()
{
    const auto m = ParseMessage(R"({"v":1,"src":"model","mode":"surround","t":5,"events":[]})");
    CHECK(m && m->events.empty() && m->mode == "surround");
}

static void invalid_numbers_and_bounds_rejected()
{
    CHECK(!ParseMessage(R"({"v":4294967297,"src":"model","mode":"stereo","t":0,"events":[]})"));
    const auto m = ParseMessage(R"({"v":1,"src":"model","mode":"stereo","t":0,"events":[
        {"id":4294967297,"cls":"Gunshot","conf":1,"az":0,"fb":1,"level":0.5},
        {"id":1,"cls":"Gunshot","conf":1,"az":1e40,"fb":1,"level":0.5},
        {"id":2,"cls":"Gunshot","conf":1,"az":0,"fb":1,"dist_m":-2.0,"level":0.5},
        {"id":3,"cls":"Gunshot","conf":1,"az":0,"fb":1,"dist_m":1e40,"level":0.5},
        {"id":4,"cls":"Gunshot","conf":1,"az":0,"fb":1,"dist_m":0.0,"level":0.5}
    ]})");
    CHECK(m && m->events.size() == 1 && m->events[0].id == 4);
}

static void pending_field_optional_bool()
{
    const auto m = ParseMessage(R"({"v":1,"src":"model","mode":"stereo","t":0,"events":[
        {"id":1,"cls":"Other","conf":0,"az":15,"fb":0,"level":0.4,"pending":true},
        {"id":2,"cls":"Door","conf":0.9,"az":45,"fb":1,"level":0.5,"pending":false},
        {"id":3,"cls":"Voice","conf":0.8,"az":-30,"fb":1,"level":0.5},
        {"id":4,"cls":"Alarm","conf":0.9,"az":0,"fb":1,"level":0.5,"pending":"yes"},
        {"id":5,"cls":"Alarm","conf":0.9,"az":0,"fb":1,"level":0.5,"pending":1}
    ]})");
    CHECK(m && m->events.size() == 3);
    if (!m || m->events.size() != 3) { return; }
    CHECK(m->events[0].pending && !m->events[1].pending && !m->events[2].pending);
}

static void version_must_be_exactly_one()
{
    CHECK(!ParseMessage(R"({"v":1.5,"src":"model","mode":"stereo","t":0,"events":[]})"));
    CHECK(!ParseMessage(R"({"v":1.0,"src":"model","mode":"stereo","t":0,"events":[]})"));
    CHECK(!ParseMessage(R"({"v":0,"src":"model","mode":"stereo","t":0,"events":[]})"));
    // 2^32 + 1 would truncate to 1 through get<int>(); it is still not version 1.
    CHECK(!ParseMessage(R"({"v":4294967297,"src":"model","mode":"stereo","t":0,"events":[]})"));
    CHECK(ParseMessage(R"({"v":1,"src":"model","mode":"stereo","t":0,"events":[]})"));
}

static void azimuth_is_normalized()
{
    const auto m = ParseMessage(R"({"v":1,"src":"model","mode":"stereo","t":0,"events":[
        {"id":1,"cls":"Door","conf":1,"az":190,"fb":1,"level":0.5},
        {"id":2,"cls":"Door","conf":1,"az":-190,"fb":1,"level":0.5},
        {"id":3,"cls":"Door","conf":1,"az":540,"fb":1,"level":0.5}]})");
    CHECK(m && m->events.size() == 3);
    if (!m || m->events.size() != 3) { return; }
    CHECK(Near(m->events[0].az, -170.0));
    CHECK(Near(m->events[1].az, 170.0));
    CHECK(m->events[2].az >= -180.0f && m->events[2].az <= 180.0f);
}

static void front_back_and_level_are_clamped()
{
    const auto m = ParseMessage(R"({"v":1,"src":"model","mode":"stereo","t":0,"events":[
        {"id":1,"cls":"Door","conf":1.5,"az":0,"fb":1.5,"level":-0.2},
        {"id":2,"cls":"Door","conf":-1,"az":0,"fb":-3,"level":2.0}]})");
    CHECK(m && m->events.size() == 2);
    if (!m || m->events.size() != 2) { return; }
    CHECK(m->events[0].fb == 1.0f && m->events[0].level == 0.0f && m->events[0].conf == 1.0f);
    CHECK(m->events[1].fb == 0.0f && m->events[1].level == 1.0f && m->events[1].conf == 0.0f);
}

static void invalid_distances_dropped()
{
    const auto m = ParseMessage(R"({"v":1,"src":"model","mode":"stereo","t":0,"events":[
        {"id":1,"cls":"Door","conf":1,"az":0,"fb":1,"level":0.5,"dist_m":-1},
        {"id":2,"cls":"Door","conf":1,"az":0,"fb":1,"level":0.5,"dist_m":1e39},
        {"id":3,"cls":"Door","conf":1,"az":0,"fb":1,"level":0.5,"elev_m":1e39},
        {"id":4,"cls":"Door","conf":1,"az":0,"fb":1,"level":0.5,"dist_m":12}]})");
    CHECK(m && m->events.size() == 1);
    if (m && m->events.size() == 1) { CHECK(m->events[0].id == 4); }
}

static void out_of_range_id_dropped()
{
    const auto m = ParseMessage(R"({"v":1,"src":"model","mode":"stereo","t":0,"events":[
        {"id":4294967297,"cls":"Door","conf":1,"az":0,"fb":1,"level":0.5},
        {"id":-1,"cls":"Door","conf":1,"az":90,"fb":1,"level":0.5}]})");
    CHECK(m && m->events.size() == 1);
    if (m && m->events.size() == 1) { CHECK(m->events[0].id == -1); }
}

static void events_are_capped()
{
    std::string json = R"({"v":1,"src":"model","mode":"stereo","t":0,"events":[)";
    for (int i = 0; i < 100; ++i)
    {
        if (i > 0) { json += ','; }
        json += R"({"id":)" + std::to_string(i + 1) + R"(,"cls":"Door","conf":1,"az":0,"fb":1,"level":0.5})";
    }
    json += "]}";
    const auto m = ParseMessage(json);
    CHECK(m && m->events.size() == kMaxEvents);
}

static void unknown_stage_and_muffled_parsed()
{
    const auto m = ParseMessage(R"({"v":1,"src":"model","mode":"surround","t":1.5,"events":[
        {"id":9,"cls":"Unknown","conf":0.0,"az":-60,"fb":1.0,"level":0.6,"stage":"direction","muffled":1.5},
        {"id":10,"cls":"Footstep","conf":0.8,"az":30,"fb":1.0,"level":0.5,"stage":"bogus"}]})");
    CHECK(m && m->events.size() == 1);
    if (!m || m->events.size() != 1) { return; }
    CHECK(m->events[0].cls == "Unknown");
    CHECK(m->events[0].stage == EventStage::Direction);
    CHECK(m->events[0].muffled && Near(*m->events[0].muffled, 1.0));
}

int main()
{
    RUN(parses_full_event);
    RUN(null_fields_are_empty);
    RUN(malformed_is_ignored);
    RUN(unknown_class_dropped);
    RUN(empty_events_ok);
    RUN(invalid_numbers_and_bounds_rejected);
    RUN(pending_field_optional_bool);
    RUN(version_must_be_exactly_one);
    RUN(azimuth_is_normalized);
    RUN(front_back_and_level_are_clamped);
    RUN(invalid_distances_dropped);
    RUN(out_of_range_id_dropped);
    RUN(events_are_capped);
    RUN(unknown_stage_and_muffled_parsed);
    return g_failures;
}
