#include "Check.h"
#include "Scene.h"

#include <algorithm>

using namespace halo;

static Event Ev(int id, const char* cls, float az, float fb = 1.0f, float level = 0.5f)
{
    Event e;
    e.id = id;
    e.cls = cls;
    e.az = az;
    e.fb = fb;
    e.level = level;
    return e;
}

static Message Msg(std::vector<Event> events, const char* src = "model")
{
    Message m;
    m.src = src;
    m.mode = "stereo";
    m.events = std::move(events);
    return m;
}

static void event_appears_then_settles()
{
    Scene scene;
    scene.Apply(Msg({Ev(1, "Gunshot", 10)}), 0.0);
    const auto marks = scene.Snapshot(0.0);
    CHECK(marks.size() == 1);
    if (marks.size() != 1) { return; }
    CHECK(marks[0].alpha > 0.99f);
    CHECK(marks[0].onsetAge == 0.0f);
    CHECK(marks[0].cls == "Gunshot");
}

static void sender_stops_marks_fade_out()
{
    Scene scene;
    scene.Apply(Msg({Ev(1, "Gunshot", 10)}), 0.0);
    const auto held = scene.Snapshot(0.5);
    CHECK(held.size() == 1 && Near(held[0].alpha, 1.0));
    const auto fading = scene.Snapshot(1.0);
    CHECK(fading.size() == 1 && fading[0].alpha > 0.0f && fading[0].alpha < 1.0f);
    CHECK(scene.Snapshot(1.41).empty());
    CHECK(scene.Idle(1.41));
    CHECK(!scene.Idle(1.0));
}

static void same_id_is_one_track()
{
    Scene scene;
    for (int i = 0; i < 5; ++i) { scene.Apply(Msg({Ev(7, "Footstep", 40.0f + i)}), 0.1 * i); }
    const auto marks = scene.Snapshot(0.4);
    CHECK(marks.size() == 1);
    CHECK(!marks.empty() && Near(marks[0].onsetAge, 0.4, 1e-3));
}

static void stale_tracks_pruned_without_messages()
{
    // The sender stops entirely: nothing calls Apply, but the redraw tick must still drop the track.
    Scene scene;
    scene.Apply(Msg({Ev(1, "Gunshot", 10)}), 0.0);
    CHECK(scene.TrackCount() == 1);
    scene.Tick(1.0);
    CHECK(scene.TrackCount() == 1); // still fading
    scene.Tick(1.41);              // hold + fade are over
    CHECK(scene.TrackCount() == 0);
    CHECK(scene.Snapshot(1.41).empty());
    CHECK(scene.Idle(1.41));
}

static void same_id_different_class_not_merged()
{
    // Sender ids are only unique within a class; id 7 reused by another class is another sound.
    Scene scene;
    scene.Apply(Msg({Ev(7, "Footstep", 10)}), 0.0);
    scene.Apply(Msg({Ev(7, "Gunshot", 10)}), 0.1);
    CHECK(scene.Snapshot(0.1).size() == 2);
}

static void zero_id_does_not_merge_different_classes()
{
    // id 0 means "no stable id": it must never act as a shared key.
    Scene scene;
    scene.Apply(Msg({Ev(0, "Door", 10), Ev(0, "Gunshot", 10)}), 0.0);
    CHECK(scene.Snapshot(0.0).size() == 2);
}

static void zero_id_same_class_still_merges_by_angle()
{
    Scene scene;
    scene.Apply(Msg({Ev(0, "Footstep", 10), Ev(0, "Footstep", 15)}), 0.0);
    CHECK(scene.Snapshot(0.0).size() == 1);
}

static void merge_across_wrap()
{
    Scene scene;
    scene.Apply(Msg({Ev(1, "Door", 179)}), 0.0);
    scene.Apply(Msg({Ev(2, "Door", -179)}), 0.1);
    CHECK(scene.Snapshot(0.1).size() == 1);
}

static void different_class_not_merged()
{
    Scene scene;
    scene.Apply(Msg({Ev(1, "Gunshot", 20), Ev(2, "Door", 20)}), 0.0);
    CHECK(scene.Snapshot(0.0).size() == 2);
}

static void mirror_when_front_back_unknown()
{
    Scene trusted;
    trusted.Apply(Msg({Ev(1, "Voice", 30, 1.0f)}), 0.0);
    const float full = trusted.Snapshot(0.0).at(0).alpha;

    Scene scene;
    scene.Apply(Msg({Ev(1, "Voice", 30, 0.2f)}), 0.0);
    auto marks = scene.Snapshot(0.0);
    CHECK(marks.size() == 2);
    if (marks.size() != 2) { return; }
    std::sort(marks.begin(), marks.end(), [](const Mark& a, const Mark& b) { return a.az < b.az; });
    CHECK(Near(marks[0].az, 30.0) && Near(marks[1].az, 150.0));
    CHECK(marks[0].mirrored && marks[1].mirrored);
    CHECK(Near(marks[0].alpha, 0.5 * full) && Near(marks[1].alpha, 0.5 * full));

    Scene left;
    left.Apply(Msg({Ev(1, "Voice", -30, 0.2f)}), 0.0);
    bool hasBackLeft = false;
    for (const Mark& m : left.Snapshot(0.0)) { hasBackLeft |= Near(m.az, -150.0); }
    CHECK(hasBackLeft);

    Scene sure;
    sure.Apply(Msg({Ev(1, "Voice", 30, 0.8f)}), 0.0);
    CHECK(sure.Snapshot(0.0).size() == 1);
}

static void bin_sets_distance()
{
    Event far = Ev(1, "Gunshot", 0);
    far.distBin = DistBin::Far;
    Event none = Ev(2, "Door", 90);
    Event meters = Ev(3, "Voice", -90);
    meters.distM = 7.0f;
    meters.distBin = DistBin::Near;
    Scene scene;
    scene.Apply(Msg({far, none, meters}), 0.0);
    for (const Mark& m : scene.Snapshot(0.0))
    {
        if (m.cls == "Gunshot") { CHECK(m.distM && Near(*m.distM, 30.0)); }
        if (m.cls == "Door") { CHECK(!m.distM); }
        if (m.cls == "Voice") { CHECK(m.distM && Near(*m.distM, 7.0)); }
    }
    CHECK(Near(BinCentreMeters(DistBin::Near), 2.5) && Near(BinCentreMeters(DistBin::Mid), 10.0));
}

static void many_events_cap_markers()
{
    static const char* classes[] = {"Alarm", "Dog", "Door", "Explosion", "Fire", "Footstep", "GlassBreak",
        "Gunshot", "Impact", "Item", "Reload", "Throwable", "Vehicle", "Voice"};
    std::vector<Event> events;
    for (int i = 0; i < 30; ++i) { events.push_back(Ev(i + 1, classes[i % 14], -180.0f + 12.0f * i)); }
    Scene scene;
    scene.Apply(Msg(events), 0.0);
    const auto marks = scene.Snapshot(0.0);
    CHECK(marks.size() == 30);
    const auto markers = std::count_if(marks.begin(), marks.end(), [](const Mark& m) { return m.marker; });
    CHECK(markers == 4);
    float lowestMarker = 1.0f, highestOther = 0.0f;
    for (const Mark& m : marks)
    {
        if (m.marker) { lowestMarker = std::min(lowestMarker, m.importance); }
        else { highestOther = std::max(highestOther, m.importance); }
    }
    CHECK(lowestMarker >= highestOther);
}

static void mirrored_marks_share_the_icon_cap()
{
    static const char* classes[] = {"Alarm", "Dog", "Door", "Explosion", "Fire", "Footstep", "GlassBreak",
        "Gunshot", "Impact", "Item", "Reload", "Throwable", "Vehicle", "Voice"};
    std::vector<Event> events;
    for (int i = 0; i < 14; ++i) { events.push_back(Ev(i + 1, classes[i], -90.0f + 12.0f * i, 0.0f)); }
    Scene scene;
    scene.Apply(Msg(events), 0.0);
    const auto marks = scene.Snapshot(0.0);
    CHECK(marks.size() == 28);
    CHECK(std::count_if(marks.begin(), marks.end(), [](const Mark& m) { return m.marker; }) == 4);
}

static void level_is_db_mapped()
{
    // level = (dB + 60) / 60, so it is the loudness term itself (weight 0.1 of the importance score).
    Scene scene;
    scene.Apply(Msg({Ev(1, "Door", -90, 1.0f, 0.9f), Ev(2, "Door", 90, 1.0f, 0.1f)}), 0.0);
    const auto marks = scene.Snapshot(0.0);
    CHECK(marks.size() == 2);
    if (marks.size() == 2) { CHECK(Near(marks[0].importance - marks[1].importance, 0.08, 1e-4)); }
}

static void src_filter()
{
    Scene scene;
    scene.Apply(Msg({Ev(1, "Door", 0)}, "ue"), 0.0);
    CHECK(scene.Snapshot(0.0).empty());
    SceneConfig config;
    config.srcFilter = "ue";
    Scene ue(config);
    ue.Apply(Msg({Ev(1, "Door", 0)}, "ue"), 0.0);
    CHECK(ue.Snapshot(0.0).size() == 1);
}

static void level_feeds_trail()
{
    Scene scene;
    scene.Apply(Msg({Ev(1, "Footstep", 0, 1.0f, 0.2f)}), 0.0);
    scene.Apply(Msg({Ev(1, "Footstep", 0, 1.0f, 0.8f)}), 0.1);
    scene.Apply(Msg({Ev(1, "Footstep", 0, 1.0f, 0.5f)}), 0.2);
    const auto marks = scene.Snapshot(0.2);
    CHECK(marks.size() == 1);
    if (marks.empty()) { return; }
    CHECK(marks[0].trail.Count == 3);
    CHECK(marks[0].trail.PeakEnvelope == 0.8f);
}

static void sender_id_requires_same_class()
{
    Scene scene;
    scene.Apply(Msg({Ev(1, "Gunshot", 0)}), 0.0);
    scene.Apply(Msg({Ev(1, "Footstep", 90)}), 0.1);
    const auto marks = scene.Snapshot(0.1);
    CHECK(marks.size() == 2);
}

static void simultaneous_nearby_same_class_ids_stay_distinct()
{
    Scene scene;
    scene.Apply(Msg({Ev(1, "Footstep", 10), Ev(2, "Footstep", 15)}), 0.0);
    CHECK(scene.Snapshot(0.0).size() == 2);
}

static void icon_cap_no_priority_inversion()
{
    Scene scene;
    // Sorted importance: Explosion (1 slot) -> Gunshot (mirrored, 2 slots -> 3 used) -> Alarm (mirrored, 2 slots, full) -> Item (1 slot, must not steal).
    scene.Apply(Msg({
        Ev(1, "Explosion", 0, 1.0f),
        Ev(2, "Gunshot", 30, 0.0f),
        Ev(3, "Alarm", -30, 0.0f),
        Ev(4, "Item", 120, 1.0f)
    }), 0.0);
    const auto marks = scene.Snapshot(0.0);
    int markers = 0;
    bool itemMarked = false;
    for (const Mark& m : marks)
    {
        if (m.marker) { ++markers; }
        if (m.cls == "Item") { itemMarked = m.marker; }
    }
    CHECK(markers == 3 && !itemMarked);
}

static void active_tracks_are_capped()
{
    static const char* classes[] = {"Alarm", "Dog", "Door", "Explosion", "Fire", "Footstep", "GlassBreak",
        "Gunshot", "Impact", "Item", "Reload", "Throwable", "Vehicle", "Voice"};
    std::vector<Event> events;
    for (int i = 0; i < 80; ++i) { events.push_back(Ev(i + 1, classes[i % 14], -180.0f + 4.0f * i)); }
    Scene scene;
    scene.Apply(Msg(events), 0.0);
    CHECK(scene.Snapshot(0.0).size() == 64);
}

static void pending_propagates_and_skips_icon_slots()
{
    Event pend = Ev(1, "Other", 25.0f, 1.0f, 0.6f);
    pend.pending = true;
    Event foot = Ev(2, "Footstep", -45.0f, 1.0f, 0.5f);

    Scene scene;
    scene.Apply(Msg({pend, foot}), 0.0);
    const auto marks = scene.Snapshot(0.1);
    CHECK(marks.size() == 2);
    bool sawPend = false, sawFoot = false;
    for (const Mark& m : marks)
    {
        if (m.cls == "Other") { CHECK(m.pending && !m.marker); sawPend = true; }
        if (m.cls == "Footstep") { CHECK(!m.pending && m.marker); sawFoot = true; }
    }
    CHECK(sawPend && sawFoot);

    Event resolved = Ev(1, "Other", 25.0f, 1.0f, 0.6f);
    resolved.pending = false;
    scene.Apply(Msg({resolved}), 0.2);
    for (const Mark& m : scene.Snapshot(0.2))
    {
        if (m.cls == "Other") { CHECK(!m.pending && m.marker && Near(m.onsetAge, 0.0)); }
    }
}

static void conf_weights_importance()
{
    Event lowConfAlarm = Ev(1, "Alarm", 0.0f, 1.0f, 0.5f);
    lowConfAlarm.conf = 0.25f;
    Event highConfFootstep = Ev(2, "Footstep", 90.0f, 1.0f, 0.5f);
    highConfFootstep.conf = 0.95f;

    Scene scene;
    scene.Apply(Msg({lowConfAlarm, highConfFootstep}), 0.0);
    const auto marks = scene.Snapshot(0.0);
    CHECK(marks.size() == 2 && marks[0].cls == "Footstep" && marks[0].importance > marks[1].importance);
}

static void merged_level_jump_repulses_onset()
{
    Scene scene;
    scene.Apply(Msg({Ev(1, "Footstep", 15.0f, 1.0f, 0.2f)}), 0.0);
    scene.Apply(Msg({Ev(1, "Footstep", 15.0f, 1.0f, 0.2f)}), 0.3);
    CHECK(Near(scene.Snapshot(0.3).at(0).onsetAge, 0.3));

    scene.Apply(Msg({Ev(1, "Footstep", 15.0f, 1.0f, 0.6f)}), 0.5);
    CHECK(Near(scene.Snapshot(0.5).at(0).onsetAge, 0.0));
}

static void unknown_promotes_in_place()
{
    Scene scene;
    Event dir = Ev(11, "Unknown", 45.0f, 1.0f, 0.5f);
    dir.stage = EventStage::Direction;
    scene.Apply(Msg({dir}), 0.0);
    const auto first = scene.Snapshot(0.0);
    CHECK(first.size() == 1 && first[0].cls == "Unknown" && first[0].stage == EventStage::Direction);

    Event cls = Ev(11, "Footstep", 48.0f, 1.0f, 0.6f);
    cls.stage = EventStage::Classified;
    cls.muffled = 0.75f;
    scene.Apply(Msg({cls}), 0.2);
    const auto second = scene.Snapshot(0.2);
    CHECK(second.size() == 1);
    if (second.size() != 1) { return; }
    CHECK(second[0].track == first[0].track);
    CHECK(second[0].cls == "Footstep" && second[0].stage == EventStage::Classified);
    CHECK(Near(second[0].onsetAge, 0.2, 1e-3));
    CHECK(Near(second[0].muffled, 0.75, 1e-3));
}

static void stereo_left_right_only_avoids_mirror()
{
    SceneConfig cfg;
    cfg.stereoMode = StereoMode::LeftRightOnly;
    Scene scene(cfg);
    scene.Apply(Msg({Ev(1, "Footstep", -35.0f, 0.0f, 0.6f), Ev(2, "Gunshot", 40.0f, 0.0f, 0.7f)}), 0.0);
    const auto marks = scene.Snapshot(0.0);
    CHECK(marks.size() == 2);
    if (marks.size() != 2) { return; }
    CHECK(!marks[0].mirrored && !marks[1].mirrored);
    bool hasLeft = false, hasRight = false;
    for (const Mark& m : marks)
    {
        if (Near(m.az, -90.0)) { hasLeft = true; }
        if (Near(m.az, 90.0)) { hasRight = true; }
    }
    CHECK(hasLeft && hasRight);
}

static void important_only_filters_low_priority()
{
    SceneConfig cfg;
    cfg.importantOnly = true;
    cfg.minImportance = 0.55f;
    Scene scene(cfg);
    scene.Apply(Msg({Ev(1, "Gunshot", 20.0f, 1.0f, 0.8f), Ev(2, "Item", -40.0f, 1.0f, 0.2f), Ev(3, "Unknown", 90.0f, 1.0f, 0.4f)}), 0.0);
    const auto marks = scene.Snapshot(0.0);
    CHECK(marks.size() == 2);
    for (const Mark& m : marks) { CHECK(m.cls != "Item"); }
    scene.SetImportantOnly(false);
    CHECK(scene.Snapshot(0.0).size() == 3);
}

static void palette_and_icons_complete()
{
    for (const char* name : {"Gunshot", "Explosion", "Footstep", "Door", "Voice", "Alarm", "GlassBreak",
                             "Throwable", "Reload", "Vehicle", "Dog", "Fire", "Impact", "Item", "Unknown"})
    {
        CHECK(StyleOf(name).icon != nullptr);
    }
    const ClassStyle defGun = StyleOf("Gunshot", Palette::Default);
    const ClassStyle deutGun = StyleOf("Gunshot", Palette::Deuteranopia);
    CHECK(std::fabs(defGun.r - deutGun.r) > 0.05f || std::fabs(defGun.g - deutGun.g) > 0.05f);
}

int main()
{
    RUN(event_appears_then_settles);
    RUN(sender_stops_marks_fade_out);
    RUN(same_id_is_one_track);
    RUN(stale_tracks_pruned_without_messages);
    RUN(same_id_different_class_not_merged);
    RUN(zero_id_does_not_merge_different_classes);
    RUN(zero_id_same_class_still_merges_by_angle);
    RUN(merge_across_wrap);
    RUN(different_class_not_merged);
    RUN(mirror_when_front_back_unknown);
    RUN(bin_sets_distance);
    RUN(many_events_cap_markers);
    RUN(mirrored_marks_share_the_icon_cap);
    RUN(level_is_db_mapped);
    RUN(src_filter);
    RUN(level_feeds_trail);
    RUN(sender_id_requires_same_class);
    RUN(simultaneous_nearby_same_class_ids_stay_distinct);
    RUN(icon_cap_no_priority_inversion);
    RUN(active_tracks_are_capped);
    RUN(pending_propagates_and_skips_icon_slots);
    RUN(conf_weights_importance);
    RUN(merged_level_jump_repulses_onset);
    RUN(unknown_promotes_in_place);
    RUN(stereo_left_right_only_avoids_mirror);
    RUN(important_only_filters_low_priority);
    RUN(palette_and_icons_complete);
    return g_failures;
}
