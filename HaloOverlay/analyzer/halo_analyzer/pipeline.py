"""One analysis window -> overlay events (design doc section 7)."""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .adapters import as_list, class_scores, overlay_scores, to_overlay
from .distance import LevelDistance, muffled_score, peak_db, power_db
from .gate import ClassGate, OnsetGate
from .protocol import Event
from .separation import extract_foreground_wiener, separate_stereo_tf, separate_surround_tf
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
    hop_s: float = 0.1                                            # analysis hop interval in seconds
    tracker_grace_hops: int = 2                                   # retain track ids across brief 1-2 hop dropouts
    track_ttl_hops: int | None = None                             # alias for tracker_grace_hops when configured
    maintain_ratio: float = 1.0                                   # hysteresis multiplier for already-tracked classes
    retrigger_margin_db: float | None = None                      # stronger onset inside grace resets onset_t/grace if rise exceeds by margin
    subtract_surround_bg: bool = False                            # subtract steady per-speaker/band background before 7.1 peaks
    direction_first: bool = False                                 # 2-stage UX: show neutral Unknown marker first, promote after confirmation
    confirm_hops: int = 2                                         # consecutive hops required before promoting Unknown -> class
    confirm_threshold: float = 0.65                               # score floor for promoting Unknown -> class in direction_first mode
    emit_muffled: bool = False                                    # attach spectral occlusion hint (0..1) around 1,500 Hz
    suppress_self_center_db: float | None = None                  # optional: suppress ultra-loud dead-center self sounds (dBFS)
    suppress_self_cone_deg: float = 12.0                          # cone around 0 deg for self-sound suppression
    emit_pending: bool = False                                    # emit neutral pending markers while waiting class_delay_s
    spatial_separation: bool = True                               # STFT spatial TF-masking when 2+ sources overlap
    spatial_tse: bool = False                                     # neural SpatialTSE target extraction over stereo STFT
    bg_subtraction: bool = False                                  # Wiener stationary background suppression via OnsetGate
    bg_sub_mode: str = "fuse"                                     # 'fg_only' or 'fuse' (0.5*orig + 0.5*fg)
    neural_separation: bool = False                               # Stage 2 SuDoRMRF3Stem neural 3-stem separation
    neural_sep_alpha: float = 0.65                                # max(orig, alpha * max_stem) score fusion weight
    streaming_mode: bool = False                                  # bypass OnsetGate/class_delay_s with median+hysteresis
    stream_causal_frames: int = 0                                 # trailing 50ms SELD frames used when streaming (0=all)
    stream_median_hops: int = 3                                   # temporal median filter window in hops
    stream_hysteresis_ratio: float = 0.65                         # sustain threshold = entry_threshold * ratio
    stream_sad_threshold: float = 0.25                            # SAD activity floor for streaming emissions


def _fold_front(az: float) -> float:
    return float(np.sign(az) * 180.0 - az) if abs(az) > 90.0 else float(az)


def _resolve_class_thresholds(config: AnalyzerConfig, classifier) -> dict[str, float]:
    if config.class_thresholds:
        return config.class_thresholds
    rec = getattr(classifier, "recommended_thresholds", None)
    if not rec:
        return {}
    out: dict[str, float] = {}
    for label, th in rec.items():
        cls = to_overlay(label, config.class_map)
        if cls is not None:
            out[cls] = min(out[cls], float(th)) if cls in out else float(th)
    return out


def _sector_key(az: float) -> int:
    return int(round(((az + 180.0) % 360.0 - 180.0) / 20.0))


class Analyzer:
    def __init__(self, classifier, spatial, spatial_name: str | None, config: AnalyzerConfig, separator=None, tse=None):
        self.classifier, self.spatial, self.spatial_name, self.config = classifier, spatial, spatial_name, config
        self.separator = separator
        self.tse = tse
        grace = config.track_ttl_hops if config.track_ttl_hops is not None else config.tracker_grace_hops
        self.onset = OnsetGate(rise_db=config.rise_db, hop_s=config.hop_s)
        self.classes = ClassGate(
            _resolve_class_thresholds(config, classifier),
            config.default_threshold,
            maintain_ratio=config.maintain_ratio,
        )
        self.distance = LevelDistance(config.reference_db, near_db=config.near_db, mid_db=config.mid_db)
        self.tracker = Tracker(grace_hops=grace)
        self.surround_bg = SurroundBackground(history_hops=max(10, int(round(3.0 / max(0.01, config.hop_s)))))
        self.bins: dict[int, str | None] = {}
        self._track_peak_db: dict[int, float] = {}
        self._prev_hop_db: float | None = None
        self._pending_votes: dict[int, tuple[str, int]] = {}      # sector_key -> (candidate_cls, consecutive_hops)
        self.active = False
        self.new_from = self.new_until = self.onset_t = float("-inf")
        self.onset_rise_db = 0.0
        self._stream_hist: deque[dict[str, float]] = deque(maxlen=max(1, int(config.stream_median_hops)))
        self._stream_active_cls: set[str] = set()
        if config.streaming_mode and config.stream_causal_frames > 0:
            for obj in (classifier, spatial):
                if obj is not None and hasattr(obj, "set_causal_frames"):
                    obj.set_causal_frames(config.stream_causal_frames)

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

    def _scores_batch(self, clips, sr):
        if len(clips) > 1 and hasattr(self.classifier, "predict_batch"):
            raw_list = self.classifier.predict_batch(clips, sr)
        else:
            raw_list = [self.classifier.predict(c, sr) for c in clips]
        return [overlay_scores(class_scores(raw), self.config.class_map) for raw in raw_list]

    def _active_bg_spectrum(self) -> np.ndarray | None:
        if not self.config.bg_subtraction:
            return None
        bg = self.onset.background_spectrum()
        if bg is None or float(bg.mean()) <= 1e-10:
            return None
        return bg

    def _scores_with_bg(self, mono, sr) -> dict[str, float]:
        bg = self._active_bg_spectrum()
        if bg is None:
            return self._scores(mono, sr)
        fg = extract_foreground_wiener(mono, sr, bg_spectrum=bg)
        if self.config.bg_sub_mode == "fg_only":
            return self._scores(fg, sr)
        s_orig, s_fg = self._scores_batch([mono, fg], sr)
        return {c: 0.5 * s_orig.get(c, 0.0) + 0.5 * s_fg.get(c, 0.0) for c in set(s_orig) | set(s_fg)}

    def _scores_batch_with_bg(self, clips, sr) -> list[dict[str, float]]:
        bg = self._active_bg_spectrum()
        if bg is None or not clips:
            return self._scores_batch(clips, sr)
        fgs = [extract_foreground_wiener(c, sr, bg_spectrum=bg) for c in clips]
        if self.config.bg_sub_mode == "fg_only":
            return self._scores_batch(fgs, sr)
        n = len(clips)
        both = self._scores_batch(list(clips) + fgs, sr)
        return [
            {c: 0.5 * orig.get(c, 0.0) + 0.5 * fg.get(c, 0.0) for c in set(orig) | set(fg)}
            for orig, fg in zip(both[:n], both[n:])
        ]

    def _scores_neural_mono(self, clip: np.ndarray, sr: int) -> dict[str, float]:
        mono = clip.mean(axis=1, keepdims=True) if clip.ndim == 2 else clip[:, None]
        if not (self.config.neural_separation and self.separator is not None):
            return self._scores_with_bg(mono, sr)
        if hasattr(self.separator, "separate_and_classify"):
            _, stem_scores_raw, mix_scores_raw = self.separator.separate_and_classify(clip, sr)
            orig = self._scores_with_bg(mono, sr)
            stem_scores = [overlay_scores(s, self.config.class_map) for s in stem_scores_raw]
            mix_s = overlay_scores(mix_scores_raw, self.config.class_map)
            alpha = float(self.config.neural_sep_alpha)
            keys = set(orig) | set(mix_s)
            for s in stem_scores:
                keys |= set(s)
            return {
                c: max(orig.get(c, 0.0), 0.5 * mix_s.get(c, 0.0), alpha * max((s.get(c, 0.0) for s in stem_scores), default=0.0))
                for c in keys
            }
        stems = self.separator.separate(clip, sr)
        if not stems:
            return self._scores_with_bg(mono, sr)
        batch_scores = self._scores_batch_with_bg([mono] + stems[:3], sr)
        orig = batch_scores[0]
        alpha = float(self.config.neural_sep_alpha)
        keys = set(orig)
        for s in batch_scores[1:]:
            keys |= set(s)
        return {
            c: max(orig.get(c, 0.0), alpha * max(s.get(c, 0.0) for s in batch_scores[1:]))
            for c in keys
        }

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

    def _surround(self, peak_window, clip, recent, sr, tracked, bg_floor=None, allow_classify: bool = True,
                  tracked_real: set[str] | None = None):
        """Each direction peak classified on the speakers facing it, so a class keeps the direction it came from."""
        peaks = surround_peaks(peak_window, sr, background=bg_floor)
        if not peaks:
            return []
        tracked_real = tracked_real if tracked_real is not None else set()
        if not allow_classify and self.config.direction_first:
            out = []
            for az, _ in peaks:
                muf = muffled_score(steer(peak_window, az), sr) if self.config.emit_muffled else None
                out.append((0.0, "Unknown", (az, 1.0, None), peak_db(steer(recent, az), sr), "direction", muf))
            return out
        if self.config.spatial_separation and len(peaks) > 1:
            steered_clips = separate_surround_tf(clip, sr, [az for az, _ in peaks])
        else:
            steered_clips = [steer(clip, az) for az, _ in peaks]
        out = []
        for (az, _), scores in zip(peaks, self._scores_batch_with_bg(steered_clips, sr)):
            muf = muffled_score(steer(peak_window, az), sr) if self.config.emit_muffled else None
            chosen = self._choose(scores, tracked)
            onset_lvl = peak_db(steer(recent, az), sr)
            if chosen:
                s, c = chosen[0]
                s2, c2, stage = self._apply_direction_first(az, s, c, tracked_real, allow_classify)
                out.append((s2, c2, (az, 1.0, None), onset_lvl, stage if self.config.direction_first else None, muf))
            elif self.config.direction_first and (tracked is None or "Unknown" in tracked):
                out.append((0.0, "Unknown", (az, 1.0, None), onset_lvl, "direction", muf))
        return sorted(out, key=lambda item: item[0], reverse=True)

    def _match_directions(self, results: list[dict], fb: float, chosen):
        """[(az, fb, dist_m) or None] per chosen class, reusing fallback unclassed results."""
        unclassed = [r for r in results if not r.get("class")]
        fallback = unclassed[0] if unclassed else None
        cls_of = [to_overlay(r.get("class"), self.config.class_map) for r in results]
        out = []
        for _, cls in chosen:
            match = next((r for r, c in zip(results, cls_of) if c == cls), None)
            if match is None:
                match = unclassed.pop(0) if unclassed else fallback
            out.append((float(match["azimuth"]), fb, match.get("distance")) if match else None)
        return out

    def _directions(self, window, sr, chosen):
        """[(az, fb, dist_m) or None] per chosen class, for stereo and mono devices."""
        if window.shape[1] == 1:
            return [(0.0, 0.0, None)] * len(chosen)  # mono device: no direction at all
        if self.spatial is None:
            return [None] * len(chosen)
        fb = self.config.fb.get(self.spatial_name, 0.0)
        results = [r for r in as_list(self.spatial.predict(window, sr)) if r.get("azimuth") is not None]
        return self._match_directions(results, fb, chosen)

    def _pending_events(self, window, recent, sr, mode: str, level: float) -> list[Event]:
        if mode == "surround":
            peaks = surround_peaks(window[-min(len(window), int(round(0.25 * sr))):], sr)
            return [Event(0, "Other", 0.0, float(az), 1.0, level, pending=True) for az, _ in peaks[:self.config.max_events]]
        if window.shape[1] == 1:
            return [Event(0, "Other", 0.0, 0.0, 0.0, level, pending=True)]
        if self.spatial is None:
            return []
        fb = float(self.config.fb.get(self.spatial_name, 0.0))
        results = [r for r in as_list(self.spatial.predict(recent, sr)) if r.get("azimuth") is not None]
        out = []
        for r in results[:self.config.max_events]:
            az = float(r["azimuth"])
            out.append(Event(0, "Other", 0.0, az if fb >= 1.0 else _fold_front(az), fb, level, pending=True))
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

    def _finalize_detections(self, kept, t: float, mode: str, level: float,
                             raw_onset_db: float | None = None) -> tuple[str, list[Event]]:
        detections = []
        for item in kept:
            if len(item) == 4:
                score, cls, (az, fb, dist_m), onset_level = item
                stage, muf = None, None
            else:
                score, cls, (az, fb, dist_m), onset_level, stage, muf = item
            folded = az if fb >= 1.0 else _fold_front(az)
            self_db = onset_level if raw_onset_db is None else max(onset_level, raw_onset_db)
            if (self.config.suppress_self_center_db is not None
                    and abs(folded) <= self.config.suppress_self_cone_deg
                    and self_db >= self.config.suppress_self_center_db):
                continue
            detections.append((score, cls, folded, fb, dist_m, onset_level, stage, muf))

        ids = self.tracker.assign([Detection(cls, az) for _, cls, az, _, _, _, _, _ in detections])

        # Pass 1: estimate before observing so the current sound never lowers its own reference.
        updated_tracks = set()
        for (_, cls, _, _, dist_m, onset_level, _, _), (track, new) in zip(detections, ids):
            if cls != "Unknown" and dist_m is None:
                if new or onset_level >= self._track_peak_db.get(track, onset_level) + 6.0:
                    self.bins[track] = self.distance.estimate(cls, onset_level, t)
                    self.distance.observe(cls, onset_level, t)
                    self._track_peak_db[track] = onset_level
                    updated_tracks.add(track)

        # Pass 2: once enough priors exist (min_obs), backfill active tracks whose dist_bin was still None.
        for (_, cls, _, _, dist_m, onset_level, _, _), (track, new) in zip(detections, ids):
            if cls != "Unknown" and dist_m is None and not new and self.bins.get(track) is None:
                self.bins[track] = self.distance.estimate(cls, onset_level, t)

        events = []
        for (score, cls, az, fb, dist_m, _, stage, muf), (track, _) in zip(detections, ids):
            dist_bin = None if (dist_m is not None or cls == "Unknown") else self.bins.get(track)
            dist_src = "model" if dist_m is not None else ("level" if dist_bin else None)
            events.append(Event(track, cls, float(score), float(az), float(fb), level,
                                dist_m=None if dist_m is None else float(dist_m), dist_bin=dist_bin, dist_src=dist_src,
                                stage=stage if self.config.direction_first else None, muffled=muf))
        live = {tid for tid, _, _ in self.tracker._tracks}
        self.bins = {k: v for k, v in self.bins.items() if k in live}
        self._track_peak_db = {k: v for k, v in self._track_peak_db.items() if k in live}
        self.active = bool(events) or any(missed > 0 for _, _, missed in self.tracker._tracks)
        return mode, events

    def _process_streaming(self, window: np.ndarray, sr: int, t: float, mode: str, level: float) -> tuple[str, list[Event]]:
        """#4A End-to-End Streaming: bypass OnsetGate/class_delay_s via temporal median + hysteresis."""
        if 10.0 * np.log10(float(np.mean(np.sum(window ** 2, axis=1))) + 1e-12) < self.config.silence_db:
            self._stream_hist.clear()
            self._stream_active_cls.clear()
            self.tracker.assign([])
            live = {tid for tid, _ in self.tracker.previous}
            self.bins = {k: v for k, v in self.bins.items() if k in live}
            self._track_peak_db = {k: v for k, v in self._track_peak_db.items() if k in live}
            self.active = False
            return mode, []

        recent = window[-min(len(window), int(round(0.25 * sr))):]
        raw_joint = None
        dir_map: dict[str, tuple[float, float, float | None]] = {}
        fb_default = None
        hop_scores: dict[str, float] = {}

        if mode == "surround" and self.spatial is self.classifier and getattr(self.classifier, "supports_surround", False):
            raw_joint = as_list(self.classifier.predict(window, sr))
            fb = float(getattr(self.classifier, "fb_certainty", 1.0))
        elif self.spatial is self.classifier and mode == "stereo":
            raw_joint = as_list(self.classifier.predict(window, sr))
            fb = float(self.config.fb.get(self.spatial_name, 0.0))
        elif mode == "surround":
            peaks = surround_peaks(recent, sr)
            if peaks:
                clips = separate_surround_tf(window, sr, [az for az, _ in peaks]) if (self.config.spatial_separation and len(peaks) > 1) else [steer(window, az) for az, _ in peaks]
                for (az, _), sc in zip(peaks, self._scores_batch(clips, sr)):
                    for c, v in sc.items():
                        if v > hop_scores.get(c, 0.0):
                            hop_scores[c] = float(v)
                            dir_map[c] = (float(az), 1.0, None)
                    if fb_default is None:
                        fb_default = (float(az), 1.0, None)
        else:
            if window.shape[1] >= 2 and self.spatial is not None:
                fb = float(self.config.fb.get(self.spatial_name, 0.0))
                sr_res = [r for r in as_list(self.spatial.predict(recent, sr)) if r.get("azimuth") is not None]
                az_vals = [float(r["azimuth"]) for r in sr_res]
                if self.config.spatial_tse and self.tse is not None and len(sr_res) > 1 and (max(az_vals) - min(az_vals) >= 20.0):
                    mixes = self.tse.extract_batch(window, sr, az_vals)
                    for r, az, sc in zip(sr_res, az_vals, self._scores_batch_with_bg(mixes, sr)):
                        d_val = (float(az), fb, r.get("distance"))
                        for c, v in sc.items():
                            if v > hop_scores.get(c, 0.0):
                                hop_scores[c] = float(v)
                                dir_map[c] = d_val
                        if fb_default is None:
                            fb_default = d_val
                else:
                    hop_scores = self._scores_neural_mono(window, sr)
                    for r in sr_res:
                        oc = to_overlay(r.get("class"), self.config.class_map)
                        d_val = (float(r["azimuth"]), fb, r.get("distance"))
                        if oc and oc not in dir_map:
                            dir_map[oc] = d_val
                        if fb_default is None:
                            fb_default = d_val
            else:
                hop_scores = self._scores_neural_mono(window, sr)
                fb_default = (0.0, 0.0, None)

        if raw_joint is not None:
            sad_val = raw_joint[0].get("sad")
            if sad_val is not None and float(sad_val) < float(self.config.stream_sad_threshold):
                hop_scores = {}
            else:
                hop_scores = overlay_scores(class_scores(raw_joint), self.config.class_map)
                for r in raw_joint:
                    if r.get("azimuth") is None:
                        continue
                    d_val = (float(r["azimuth"]), fb, r.get("distance"))
                    oc = to_overlay(r.get("class"), self.config.class_map)
                    if oc and oc not in dir_map:
                        dir_map[oc] = d_val
                    if fb_default is None:
                        fb_default = d_val

        self._stream_hist.append(hop_scores)
        all_cls = set().union(*self._stream_hist)
        med_scores = {c: float(np.median([h.get(c, 0.0) for h in self._stream_hist])) for c in all_cls}

        hyst = float(self.config.stream_hysteresis_ratio)
        passing = []
        for c, sc in med_scores.items():
            th_on = float(self.classes.thresholds.get(c, self.classes.default))
            th = th_on * hyst if c in self._stream_active_cls else th_on
            if sc >= th:
                passing.append((sc, c))
        passing.sort(reverse=True)
        passing = passing[:self.config.max_events]
        self._stream_active_cls = {c for _, c in passing}

        obs_level = peak_db(recent, sr) if mode == "stereo" else level
        kept = [
            (sc, c, dir_map.get(c) or fb_default, obs_level)
            for sc, c in passing
            if (dir_map.get(c) or fb_default) is not None
        ]
        if not kept:
            self._finalize_detections([], t, mode, level)
            if self.config.emit_pending and (hop_scores or fb_default is not None):
                if raw_joint is not None:
                    pend = [
                        Event(
                            0,
                            "Other",
                            0.0,
                            float(r["azimuth"]) if fb >= 1.0 else _fold_front(float(r["azimuth"])),
                            fb,
                            level,
                            pending=True,
                        )
                        for r in raw_joint[:self.config.max_events]
                        if r.get("azimuth") is not None
                    ]
                else:
                    dirs = list(dir_map.values()) if dir_map else ([fb_default] if fb_default is not None else [])
                    pend = [
                        Event(
                            0,
                            "Other",
                            0.0,
                            float(az) if float(fb_v) >= 1.0 else _fold_front(float(az)),
                            float(fb_v),
                            level,
                            pending=True,
                        )
                        for az, fb_v, _ in dirs[:self.config.max_events]
                    ]
                if not pend:
                    pend = self._pending_events(window, recent, sr, mode, level)
                return mode, pend
            return mode, []
        return self._finalize_detections(kept, t, mode, level)

    def process(self, window: np.ndarray, sr: int, t: float) -> tuple[str, list[Event]]:
        window = np.asarray(window, dtype=np.float32)
        mode = "surround" if layout_for(window.shape[1]) else "stereo"
        hop = window[-int(round(self.config.hop_s * sr)):]
        hop_db = 10.0 * np.log10(float(np.mean(np.sum(hop ** 2, axis=1))) + 1e-12)
        level = float(np.clip((hop_db + 60.0) / 60.0, 0.0, 1.0))
        if self.config.streaming_mode:
            return self._process_streaming(window, sr, t, mode, level)

        bg_floor = self.surround_bg.update(hop, sr) if (mode == "surround" and self.config.subtract_surround_bg) else None
        onset = self.onset.update(window, sr)
        rise_db = self.onset.last_rise_db
        if power_db(window) < self.config.silence_db:
            # Embeddings ignore level, so an inaudible reverb tail would still score like the sound itself.
            self.tracker.clear()
            self._pending_votes.clear()
            self.bins.clear()
            self._track_peak_db.clear()
            self._prev_hop_db = None
            self.active = False
            return mode, []
        if onset:
            if t > self.new_until:  # a new sound; onsets inside an open grace (steps, bursts) do not push the decision back
                self.new_from, self.onset_t = t + self.config.class_delay_s, t
                self.new_until = t + self.config.onset_grace_s
                self.onset_rise_db = rise_db
            elif (self.config.retrigger_margin_db is not None
                  and rise_db >= self.onset_rise_db + self.config.retrigger_margin_db):
                # A substantially stronger transient preempts a weaker background-triggered grace window.
                self.new_from, self.onset_t = t + self.config.class_delay_s, t
                self.new_until = t + self.config.onset_grace_s
                self.onset_rise_db = rise_db
            elif self._prev_hop_db is not None and hop_db - self._prev_hop_db >= 6.0:
                self.onset_t = t
        self._prev_hop_db = hop_db
        recent = window[-int(round(0.2 * sr)):]
        # The onset hop holds only 0.1 s of the sound: its class is decided from class_delay_s until the grace ends.
        in_grace = self.onset_t <= t <= self.new_until
        allow_new = self.new_from <= t <= self.new_until
        early_direction = self.config.direction_first and in_grace and not allow_new
        if not allow_new and not early_direction and not self.active:
            self.tracker.assign([])
            if self.config.emit_pending and self.onset_t <= t < self.new_from:
                return mode, self._pending_events(window, recent, sr, mode, level)
            return mode, []

        # Outside an onset's grace period only sounds already being tracked may continue.
        tracked_all = {d.cls for _, d, _ in self.tracker._tracks}
        tracked_real = {c for c in tracked_all if c != "Unknown"}
        tracked = None if (allow_new or early_direction) else tracked_all
        allow_classify = allow_new or bool(tracked_real)
        clip = self._since_onset(window, sr, t)
        since_n = len(window) if self.onset_t == float("-inf") else int(round((t - self.onset_t + 0.15) * sr))
        if mode == "surround":
            if self.spatial is self.classifier and getattr(self.classifier, "supports_surround", False):
                raw_joint = as_list(self.classifier.predict(clip, sr))
                joint_scores = overlay_scores(class_scores(raw_joint), self.config.class_map)
                chosen = self._choose(joint_scores, tracked)[:self.config.max_events]
                fb = float(getattr(self.classifier, "fb_certainty", 1.0))
                dirs = self._match_directions(raw_joint, fb, chosen)
                fb_default = next(
                    ((float(r["azimuth"]), fb, r.get("distance")) for r in raw_joint if r.get("azimuth") is not None),
                    None,
                )
                kept = [
                    (score, cls, d or fb_default, level, None, None)
                    for (score, cls), d in zip(chosen, dirs)
                    if (d or fb_default)
                ]
            else:
                peak_window = window[-min(len(window), max(int(round(0.25 * sr)), since_n)):] if (allow_new or early_direction) else window
                kept = self._surround(peak_window, clip, recent, sr, tracked, bg_floor=bg_floor,
                                      allow_classify=allow_classify, tracked_real=tracked_real)[:self.config.max_events]
        else:
            dir_window = window[-min(len(window), max(len(recent), since_n)):]
            stereo_level = peak_db(recent, sr)
            muf = muffled_score(window, sr) if self.config.emit_muffled else None
            if not allow_classify and self.config.direction_first:
                d = self._stereo_unknown_direction(dir_window, sr)
                kept = [(0.0, "Unknown", d, stereo_level, "direction", muf)] if d else []
            else:
                if dir_window.shape[1] >= 2 and self.spatial is not None:
                    fb = self.config.fb.get(self.spatial_name, 0.0)
                    if self.spatial is self.classifier:
                        raw_joint = as_list(self.classifier.predict(clip, sr))
                        joint_scores = overlay_scores(class_scores(raw_joint), self.config.class_map)
                        chosen = self._choose(joint_scores, tracked)[:self.config.max_events]
                        dirs = self._match_directions(raw_joint, fb, chosen)
                        fb_default = next(
                            ((float(r["azimuth"]), fb, r.get("distance")) for r in raw_joint if r.get("azimuth") is not None),
                            None,
                        )
                        raw_kept = [
                            (score, cls, d or fb_default, stereo_level)
                            for (score, cls), d in zip(chosen, dirs)
                            if (d or fb_default)
                        ]
                    else:
                        spatial_results = [r for r in as_list(self.spatial.predict(dir_window, sr)) if r.get("azimuth") is not None]
                        az_vals = [float(r["azimuth"]) for r in spatial_results]
                        if len(spatial_results) > 1 and (max(az_vals) - min(az_vals) >= 20.0):
                            if self.config.neural_separation and self.separator is not None and not self.config.spatial_separation:
                                chosen = self._choose(self._scores_neural_mono(clip, sr), tracked)[:self.config.max_events]
                                dirs = self._match_directions(spatial_results, fb, chosen)
                                raw_kept = [(score, cls, d, stereo_level) for (score, cls), d in zip(chosen, dirs) if d]
                            else:
                                if self.config.spatial_tse and self.tse is not None:
                                    mixes = self.tse.extract_batch(clip, sr, az_vals)
                                elif self.config.spatial_separation:
                                    mixes = separate_stereo_tf(clip, sr, az_vals)
                                else:
                                    mixes = []
                                    for az in az_vals:
                                        theta = np.radians(np.clip(az, -90.0, 90.0) + 90.0) * 0.5
                                        mixes.append((np.cos(theta) * clip[:, 0] + np.sin(theta) * clip[:, 1])[:, None])
                                branch_scores = self._scores_batch_with_bg(mixes, sr)
                                if self.config.neural_separation and self.separator is not None:
                                    stems = self.separator.separate(clip, sr)
                                    if stems:
                                        stem_scores = self._scores_batch_with_bg(stems[:3], sr)
                                        alpha = float(self.config.neural_sep_alpha)
                                        merged = []
                                        for bs in branch_scores:
                                            keys = set(bs)
                                            for ss in stem_scores:
                                                keys |= set(ss)
                                            merged.append({
                                                c: max(bs.get(c, 0.0), alpha * max(ss.get(c, 0.0) for ss in stem_scores))
                                                for c in keys
                                            })
                                        branch_scores = merged
                                raw_kept = []
                                for r, az, scores in zip(spatial_results, az_vals, branch_scores):
                                    chosen = self._choose(scores, tracked)
                                    if chosen:
                                        raw_kept.append((chosen[0][0], chosen[0][1], (az, fb, r.get("distance")), stereo_level))
                                raw_kept = sorted(raw_kept, reverse=True)[:self.config.max_events]
                        else:
                            chosen = self._choose(self._scores_neural_mono(clip, sr), tracked)[:self.config.max_events]
                            dirs = self._match_directions(spatial_results, fb, chosen)
                            raw_kept = [(score, cls, d, stereo_level) for (score, cls), d in zip(chosen, dirs) if d]
                else:
                    chosen = self._choose(self._scores_neural_mono(clip, sr), tracked)[:self.config.max_events]
                    raw_kept = [(score, cls, d, stereo_level) for (score, cls), d in zip(chosen, self._directions(dir_window, sr, chosen)) if d]

                if self.config.direction_first:
                    kept = []
                    for score, cls, d, obs_lvl in raw_kept:
                        s2, c2, stage = self._apply_direction_first(d[0], score, cls, tracked_real, allow_classify)
                        kept.append((s2, c2, d, obs_lvl, stage, muf))
                    if not kept and (tracked is None or "Unknown" in tracked):
                        d = self._stereo_unknown_direction(dir_window, sr)
                        if d:
                            kept = [(0.0, "Unknown", d, stereo_level, "direction", muf)]
                else:
                    kept = [(score, cls, d, obs_lvl, None, muf) for score, cls, d, obs_lvl in raw_kept]
        return self._finalize_detections(kept, t, mode, level, raw_onset_db=peak_db(recent, sr))
