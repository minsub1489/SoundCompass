"""One analysis window -> overlay events (design doc section 7)."""
from dataclasses import dataclass, field

import numpy as np

from .adapters import as_list, class_scores, overlay_scores, to_overlay
from .distance import LevelDistance, muffled_score, peak_db, power_db
from .gate import ClassGate, OnsetGate
from .protocol import Event
from .surround import SurroundBackground, layout_for, steer, surround_peaks
from .tracker import Detection, Tracker


@dataclass
class AnalyzerConfig:
    fb: dict[str, float] = field(default_factory=dict)            # spatial adapter name -> front/back certainty
    class_thresholds: dict[str, float] = field(default_factory=dict)
    default_threshold: float = 0.3
    max_events: int = 3
    reference_db: dict[str, float] = field(default_factory=dict)  # LevelDistance start values per class
    rise_db: float = 9.0                                          # OnsetGate: rise over the band background
    near_db: float = 6.0                                          # LevelDistance bin edges below the reference
    mid_db: float = 18.0
    onset_grace_s: float = 0.5                                    # new classes may start this long after an onset
    class_delay_s: float = 0.0                                    # ...but not before this: let the window fill with the sound
    silence_db: float = -75.0                                     # 1 s window power (dBFS, summed over channels) below this is silence
    class_map: dict[str, str] = field(default_factory=dict)       # model label -> overlay class (adapters.py)
    hop_s: float = 0.1                                            # analysis hop duration in seconds
    track_ttl_hops: int = 0                                       # coast tracks across brief dropouts (0 = break immediately)
    maintain_ratio: float = 1.0                                   # hysteresis multiplier for already-tracked classes
    retrigger_margin_db: float | None = None                      # stronger onset inside grace resets onset_t if rise exceeds by margin
    subtract_surround_bg: bool = False                            # subtract steady per-speaker/band background before 7.1 peaks
    direction_first: bool = False                                 # 2-stage UX: show neutral Unknown marker first, promote after confirmation
    confirm_hops: int = 2                                         # consecutive hops required before promoting Unknown -> class
    confirm_threshold: float = 0.65                               # score floor for promoting Unknown -> class in direction_first mode
    emit_muffled: bool = False                                    # attach spectral occlusion hint (0..1) around 1,500 Hz
    suppress_self_center_db: float | None = None                  # optional: suppress ultra-loud dead-center self sounds (dBFS)
    suppress_self_cone_deg: float = 12.0                          # cone around 0 deg for self-sound suppression


def _fold_front(az: float) -> float:
    return float(np.sign(az) * 180.0 - az) if abs(az) > 90.0 else float(az)


def _sector_key(az: float) -> int:
    return int(round(((az + 180.0) % 360.0 - 180.0) / 20.0))


class Analyzer:
    def __init__(self, classifier, spatial, spatial_name: str | None, config: AnalyzerConfig):
        self.classifier, self.spatial, self.spatial_name, self.config = classifier, spatial, spatial_name, config
        self.onset = OnsetGate(rise_db=config.rise_db, hop_s=config.hop_s)
        self.classes = ClassGate(config.class_thresholds, config.default_threshold, maintain_ratio=config.maintain_ratio)
        self.distance = LevelDistance(config.reference_db, near_db=config.near_db, mid_db=config.mid_db)
        self.tracker = Tracker(ttl_hops=config.track_ttl_hops)
        self.surround_bg = SurroundBackground(history_hops=max(10, int(round(3.0 / max(0.01, config.hop_s)))))
        self.bins: dict[int, str | None] = {}
        self._pending_votes: dict[int, tuple[str, int]] = {}      # sector_key -> (candidate_cls, consecutive_hops)
        self.active = False
        self.new_from = self.new_until = self.onset_t = float("-inf")
        self.onset_rise_db = 0.0

    def _since_onset(self, window, sr, t):
        """The window from 50 ms before the onset hop, moved to the front and zero-padded: the heads were trained on
        chunks that start just before the sound (train_head.py), while a live window has a new sound at its end and
        older sounds in front of it. The whole window once the sound fills it."""
        n = int(round((t - self.onset_t + self.config.hop_s + 0.05) * sr))
        if n >= len(window):
            return window
        clip = np.zeros_like(window)
        clip[:n] = window[-n:]
        return clip

    def _scores(self, mono, sr):
        return overlay_scores(class_scores(self.classifier.predict(mono, sr)), self.config.class_map)

    def _choose(self, scores, tracked):
        """(score, class) that pass their threshold, best first; outside an onset's grace only tracked classes."""
        out = []
        for c, s in scores.items():
            if tracked is None:
                if self.classes.passes(c, s):
                    out.append((s, c))
            elif c in tracked and self.classes.passes_tracked(c, s):
                out.append((s, c))
        return sorted(out, reverse=True)

    def _apply_direction_first(self, az: float, score: float, cls: str, tracked_real: set[str], allow_classify: bool):
        """2-stage confirmation: emit Unknown immediately, promote once the same class passes confirm_hops in a row."""
        if not self.config.direction_first:
            return score, cls, "classified"
        key = _sector_key(az)
        if cls in tracked_real:
            self._pending_votes.pop(key, None)
            return score, cls, "classified"
        if not allow_classify or not cls:
            return 0.0, "Unknown", "direction"
        floor = max(self.config.confirm_threshold, self.classes.threshold_for(cls))
        if score >= floor:
            prev_cls, count = self._pending_votes.get(key, ("", 0))
            count = count + 1 if prev_cls == cls else 1
            self._pending_votes[key] = (cls, count)
            if count >= max(1, self.config.confirm_hops):
                self._pending_votes.pop(key, None)
                return score, cls, "classified"
        else:
            self._pending_votes.pop(key, None)
        return float(score), "Unknown", "direction"

    def _surround(self, window, clip, sr, tracked, bg_floor, allow_classify: bool, tracked_real: set[str]):
        """Each direction peak classified on the speakers facing it, so a class keeps the direction it came from."""
        out = []
        peaks = surround_peaks(window, sr, background=bg_floor)
        for az, _ in peaks:
            steered_clip = steer(clip, az)
            muf = muffled_score(steer(window, az), sr) if self.config.emit_muffled else None
            if not allow_classify and self.config.direction_first:
                out.append((0.0, "Unknown", (az, 1.0, None), "direction", muf))
                continue
            chosen = self._choose(self._scores(steered_clip, sr), tracked)
            if chosen:
                s, c = chosen[0]
                s2, c2, stage = self._apply_direction_first(az, s, c, tracked_real, allow_classify)
                out.append((s2, c2, (az, 1.0, None), stage, muf))
            elif self.config.direction_first and (tracked is None or "Unknown" in tracked):
                out.append((0.0, "Unknown", (az, 1.0, None), "direction", muf))
        return sorted(out, key=lambda item: item[0], reverse=True)

    def _directions(self, window, sr, chosen):
        """[(az, fb, dist_m) or None] per chosen class, for stereo and mono devices."""
        if window.shape[1] == 1:
            return [(0.0, 0.0, None)] * len(chosen)  # mono device: no direction at all
        if self.spatial is None:
            return [None] * len(chosen)
        fb = self.config.fb.get(self.spatial_name, 0.0)
        results = [r for r in as_list(self.spatial.predict(window, sr)) if r.get("azimuth") is not None]
        unclassed = [r for r in results if not r.get("class")]
        cls_of = [to_overlay(r.get("class"), self.config.class_map) for r in results]
        out = []
        for _, cls in chosen:
            match = next((r for r, c in zip(results, cls_of) if c == cls), None) or (unclassed.pop(0) if unclassed else None)
            out.append((float(match["azimuth"]), fb, match.get("distance")) if match else None)
        return out

    def _stereo_unknown_direction(self, window, sr):
        if window.shape[1] == 1:
            return (0.0, 0.0, None)
        if self.spatial is None:
            return None
        fb = self.config.fb.get(self.spatial_name, 0.0)
        results = [r for r in as_list(self.spatial.predict(window, sr)) if r.get("azimuth") is not None]
        if not results:
            return None
        r = results[0]
        return (float(r["azimuth"]), fb, r.get("distance"))

    def process(self, window: np.ndarray, sr: int, t: float) -> tuple[str, list[Event]]:
        window = np.asarray(window, dtype=np.float32)
        mode = "surround" if layout_for(window.shape[1]) else "stereo"
        hop = window[-int(round(self.config.hop_s * sr)):]
        bg_floor = self.surround_bg.update(hop, sr) if (mode == "surround" and self.config.subtract_surround_bg) else None
        onset = self.onset.update(window, sr)
        rise_db = self.onset.last_rise_db
        if power_db(window) < self.config.silence_db:
            # Embeddings ignore level, so an inaudible reverb tail would still score like the sound itself.
            self.tracker.clear()
            self._pending_votes.clear()
            self.active = False
            return mode, []
        if onset and t > self.new_until:  # a new sound; onsets inside an open grace must not extend it
            self.new_from, self.onset_t = t + self.config.class_delay_s, t
            self.new_until = t + self.config.onset_grace_s
            self.onset_rise_db = rise_db
        elif (onset and self.config.retrigger_margin_db is not None
              and rise_db >= self.onset_rise_db + self.config.retrigger_margin_db):
            # A substantially stronger transient preempts a weaker background-triggered grace window.
            self.new_from, self.onset_t = t + self.config.class_delay_s, t
            self.new_until = t + self.config.onset_grace_s
            self.onset_rise_db = rise_db

        # The onset hop holds only 0.1 s of the sound: its class is decided from class_delay_s until the grace ends.
        in_grace = self.onset_t <= t <= self.new_until
        allow_new = self.new_from <= t <= self.new_until
        early_direction = self.config.direction_first and in_grace and not allow_new
        if not allow_new and not early_direction and not self.active:
            self.tracker.assign([])
            return mode, []

        # Outside an onset's grace period only sounds already being tracked may continue.
        tracked_all = {d.cls for _, d in self.tracker.previous} | {d.cls for _, d, _ in self.tracker._coasting}
        tracked_real = {c for c in tracked_all if c != "Unknown"}
        tracked = None if (allow_new or early_direction) else tracked_all
        allow_classify = allow_new or bool(tracked_real)
        clip = self._since_onset(window, sr, t)
        if mode == "surround":
            kept = self._surround(window, clip, sr, tracked, bg_floor, allow_classify, tracked_real)[:self.config.max_events]
        else:
            muf = muffled_score(window, sr) if self.config.emit_muffled else None
            if not allow_classify and self.config.direction_first:
                d = self._stereo_unknown_direction(window, sr)
                kept = [(0.0, "Unknown", d, "direction", muf)] if d else []
            else:
                chosen = self._choose(self._scores(clip.mean(axis=1, keepdims=True), sr), tracked)[:self.config.max_events]
                dirs = self._directions(window, sr, chosen)
                kept = []
                for (score, cls), d in zip(chosen, dirs):
                    if d:
                        s2, c2, stage = self._apply_direction_first(d[0], score, cls, tracked_real, allow_classify)
                        kept.append((s2, c2, d, stage, muf))
                if not kept and self.config.direction_first and (tracked is None or "Unknown" in tracked):
                    d = self._stereo_unknown_direction(window, sr)
                    if d:
                        kept = [(0.0, "Unknown", d, "direction", muf)]

        onset_level = peak_db(window[-int(round(0.2 * sr)):], sr)
        detections = []
        for score, cls, (az, fb, dist_m), stage, muf in kept:
            folded = az if fb >= 1.0 else _fold_front(az)
            if (self.config.suppress_self_center_db is not None
                    and abs(folded) <= self.config.suppress_self_cone_deg
                    and onset_level >= self.config.suppress_self_center_db):
                continue
            detections.append((score, cls, folded, fb, dist_m, stage if self.config.direction_first else None, muf))

        ids = self.tracker.assign([Detection(cls, az) for _, cls, az, _, _, _, _ in detections])

        # Summed channel power, the same aggregation as peak_db: averaging would make one of eight speakers 9 dB quiet.
        level = float(np.clip((power_db(hop) + 60.0) / 60.0, 0.0, 1.0))
        events = []
        for (score, cls, az, fb, dist_m, stage, muf), (track, new) in zip(detections, ids):
            if cls != "Unknown" and dist_m is None and (new or track not in self.bins):
                # Estimate first, observe second: the current sample must not be part of its own reference.
                self.bins[track] = self.distance.estimate(cls, onset_level, t)
                self.distance.observe(cls, onset_level, t)
            dist_bin = None if dist_m is not None else self.bins.get(track)
            dist_src = "model" if dist_m is not None else ("level" if dist_bin else None)
            events.append(Event(track, cls, float(score), float(az), float(fb), level,
                                dist_m=None if dist_m is None else float(dist_m), dist_bin=dist_bin, dist_src=dist_src,
                                stage=stage, muffled=muf))
        live = {track for track, _ in ids} | {tid for tid, _, _ in self.tracker._coasting}
        self.bins = {k: v for k, v in self.bins.items() if k in live}
        self.active = bool(events) or bool(self.tracker._coasting)
        return mode, events
