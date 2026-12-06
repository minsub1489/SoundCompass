#include "Scene.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "HaloMath.h"
#include "SoundImportancePolicy.h"

namespace halo
{
float BinCentreMeters(DistBin bin)
{
    switch (bin)
    {
    case DistBin::Near: return 2.5f;
    case DistBin::Mid: return 10.0f;
    case DistBin::Far: return 30.0f;
    }
    return 10.0f;
}

Scene::Scene(SceneConfig config) : config_(std::move(config)) {}

float Scene::Alpha(const Track& track, double now) const
{
    return SoundCompassPresentation::Retention(now - track.lastSeen, config_.holdSeconds, config_.fadeSeconds);
}

void Scene::Apply(const Message& message, double now)
{
    tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(), [&](const Track& t) { return Alpha(t, now) <= 0.0f; }),
        tracks_.end());
    if (message.src != config_.srcFilter) { return; }

    std::vector<bool> touched(tracks_.size(), false);
    const auto touch = [&](size_t idx, const Event& event, bool isNew)
    {
        Track& track = tracks_[idx];
        const float prevLevel = track.last.level;
        const bool wasPending = track.last.pending;
        if (!isNew && ((wasPending && !event.pending) ||
            (event.level - prevLevel >= 0.15f && (now - track.onset) >= 0.25)))
        {
            track.onset = now;
        }
        track.senderId = event.id;
        track.last = event;
        track.lastSeen = now;
        track.trail.Observe(event.level, now, 0.0f, config_.holdSeconds, config_.fadeSeconds);
        touched[idx] = true;
    };

    // Pass 1: exact senderId + class match so restarted/stateless IDs never hijack another class's track.
    std::vector<const Event*> unmatched;
    unmatched.reserve(message.events.size());
    for (const Event& event : message.events)
    {
        bool matched = false;
        for (size_t i = 0; i < tracks_.size(); ++i)
        {
            if (tracks_[i].senderId == event.id && tracks_[i].last.cls == event.cls)
            {
                touch(i, event, false);
                matched = true;
                break;
            }
        }
        if (!matched) { unmatched.push_back(&event); }
    }

    // Pass 2: merge unseen IDs by (cls, azimuth) only into tracks not already claimed in this message.
    for (const Event* event : unmatched)
    {
        bool merged = false;
        for (size_t i = 0; i < tracks_.size(); ++i)
        {
            if (!touched[i] && tracks_[i].last.cls == event->cls &&
                std::fabs(AngleDiff(tracks_[i].last.az, event->az)) <= config_.mergeDegrees)
            {
                touch(i, *event, false);
                merged = true;
                break;
            }
        }
        if (!merged && tracks_.size() < config_.maxTracks)
        {
            Track track;
            track.key = nextKey_++;
            track.onset = now;
            tracks_.push_back(track);
            touched.push_back(false);
            touch(tracks_.size() - 1, *event, true);
        }
    }
}

std::vector<Mark> Scene::Snapshot(double now) const
{
    struct Ranked { const Track* track; float alpha; float importance; };
    std::vector<Ranked> ranked;
    for (const Track& track : tracks_)
    {
        const float alpha = Alpha(track, now);
        if (alpha <= 0.0f) { continue; }
        std::optional<float> distance = track.last.distM;
        if (!distance && track.last.distBin) { distance = BinCentreMeters(*track.last.distBin); }
        const float db = track.last.level * 60.0f - 60.0f; // protocol: level = (dB + 60) / 60
        const float rawImportance = SoundCompassImportance::Score(StyleOf(track.last.cls).baseImportance,
            distance ? *distance : std::numeric_limits<float>::quiet_NaN(), db);
        const float importance = rawImportance * std::clamp(track.last.conf, 0.25f, 1.0f);
        ranked.push_back({&track, alpha, importance});
    }
    std::stable_sort(ranked.begin(), ranked.end(), [](const Ranked& a, const Ranked& b) { return a.importance > b.importance; });

    std::vector<Mark> marks;
    int iconSlots = 0; // the icon cap counts icons on screen, so a mirrored track uses two
    bool iconBudgetFull = false;
    for (size_t index = 0; index < ranked.size(); ++index)
    {
        const Track& track = *ranked[index].track;
        Mark mark;
        mark.track = track.key;
        mark.cls = track.last.cls;
        mark.az = track.last.az;
        mark.distM = track.last.distM;
        if (!mark.distM && track.last.distBin) { mark.distM = BinCentreMeters(*track.last.distBin); }
        mark.elevM = track.last.elevM;
        mark.alpha = ranked[index].alpha;
        mark.onsetAge = static_cast<float>(now - track.onset);
        mark.importance = ranked[index].importance;
        mark.pending = track.last.pending;
        const bool mirrored = track.last.fb < config_.mirrorBelowFb;
        if (!mark.pending)
        {
            const int slotsNeeded = mirrored ? 2 : 1;
            if (!iconBudgetFull && iconSlots + slotsNeeded <= config_.maxMarkers)
            {
                mark.marker = true;
                iconSlots += slotsNeeded;
            }
            else
            {
                iconBudgetFull = true;
            }
        }
        mark.trail = track.trail;
        if (mirrored)
        {
            // Front/back unknown: show both candidates, each at half strength.
            mark.mirrored = true;
            mark.alpha *= 0.5f;
            Mark back = mark;
            back.az = static_cast<float>(AngleDiff(180.0 - mark.az, 0.0));
            marks.push_back(mark);
            marks.push_back(back);
        }
        else
        {
            marks.push_back(mark);
        }
    }
    return marks;
}

bool Scene::Idle(double now) const
{
    return std::none_of(tracks_.begin(), tracks_.end(), [&](const Track& t) { return Alpha(t, now) > 0.0f; });
}
}
