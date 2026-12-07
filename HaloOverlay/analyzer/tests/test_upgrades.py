import json
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from halo_analyzer.__main__ import load_config, warmup_models
from halo_analyzer.adapters import load_adapter
from halo_analyzer.distance import muffled_score
from halo_analyzer.gate import ClassGate
from halo_analyzer.pipeline import Analyzer, AnalyzerConfig
from halo_analyzer.protocol import Event, encode
from halo_analyzer.surround import LAYOUT_71, SurroundBackground, surround_peaks
from halo_analyzer.tracker import Detection, Tracker
from synth import noise, pan_71

FAKE = Path(__file__).parent / "fake_modeleval"
SR = 48000


def _burst71(az: float, amp: float = 1.0, seed: int = 0) -> np.ndarray:
    mono = np.zeros(SR, np.float32)
    mono[-int(0.2 * SR):] = noise(0.2, seed=seed) * amp
    return pan_71(mono, az, LAYOUT_71)


def test_surround_background_subtraction_prevents_front_bgm_pull():
    """Steady FL/FR background music must not mask or pull a transient sound from behind (-120 deg)."""
    bgm = np.zeros((SR, 8), np.float32)
    t_bed = noise(1.0, seed=10) * 0.25
    bgm[:, 0] = t_bed  # FL (-30)
    bgm[:, 1] = t_bed  # FR (+30) -> energy vector straight ahead (0 deg)

    bg = SurroundBackground(history_hops=10)
    hop_len = int(0.1 * SR)
    floor = None
    for i in range(6):
        floor = bg.update(bgm[i * hop_len:(i + 1) * hop_len], SR)
    assert floor is not None

    mix = bgm + _burst71(-120.0, amp=0.5, seed=11)
    peaks = surround_peaks(mix, SR, background=floor)
    assert peaks
    err = abs((peaks[0][0] - (-120.0) + 180.0) % 360.0 - 180.0)
    assert err <= 15.0


def test_stronger_onset_retriggers_grace_window():
    """A loud target sound arriving during a weak background-triggered grace preempts onset_t."""
    classifier = load_adapter("fake_classifier", FAKE, "cpu")
    analyzer = Analyzer(classifier, None, None,
                        AnalyzerConfig(rise_db=9.0, class_delay_s=0.1, onset_grace_s=0.5, retrigger_margin_db=6.0))
    steady = np.random.default_rng(1).standard_normal((SR, 8)).astype(np.float32) * 0.005
    for i in range(5):
        analyzer.process(steady, SR, i * 0.1)

    # Moderate +12 dB bump opens grace at t=0.5
    weak = steady.copy()
    weak[-int(0.1 * SR):] *= 4.5
    analyzer.process(weak, SR, 0.5)
    assert analyzer.onset_t == pytest.approx(0.5)

    # Strong target burst arrives at t=0.6 inside grace -> re-triggers onset_t to 0.6
    strong = steady.copy()
    strong[-int(0.1 * SR):] += _burst71(90.0, amp=4.0, seed=2)[-int(0.1 * SR):]
    analyzer.process(strong, SR, 0.6)
    assert analyzer.onset_t == pytest.approx(0.6)


def test_tracker_coasting_and_unknown_promotion():
    tracker = Tracker(max_gap_deg=20.0, ttl_hops=2)
    (tid, is_new), = tracker.assign([Detection("Unknown", 45.0)])
    assert is_new
    # 1 missed hop coasts without breaking the track
    assert tracker.assign([]) == []
    # Promotion from Unknown -> Footstep within angle gap preserves the exact track ID
    (tid2, is_new2), = tracker.assign([Detection("Footstep", 50.0)])
    assert tid2 == tid and not is_new2
    # Exceeding ttl_hops (3 missed hops) finally breaks the track
    for _ in range(3):
        tracker.assign([])
    (tid3, is_new3), = tracker.assign([Detection("Footstep", 50.0)])
    assert tid3 != tid and is_new3


def test_direction_first_two_stage_promotion_reduces_early_mislabel():
    """In direction_first mode: neutral Unknown immediately on onset, promoted after 2 confirming hops."""
    classifier = load_adapter("fake_classifier", FAKE, "cpu")
    seq = iter([
        {"class": "Gunshot", "scores": {"Gunshot": 0.52, "Footstep": 0.40}},  # early noisy hop (< 0.65)
        {"class": "Footstep", "scores": {"Footstep": 0.72, "Gunshot": 0.10}}, # 1st confirming hop
        {"class": "Footstep", "scores": {"Footstep": 0.78, "Gunshot": 0.08}}, # 2nd confirming hop -> promote!
    ])
    classifier.predict = lambda audio, sr: next(seq)
    cfg = AnalyzerConfig(
        class_delay_s=0.1,
        onset_grace_s=0.6,
        direction_first=True,
        confirm_hops=2,
        confirm_threshold=0.65,
        track_ttl_hops=2,
    )
    analyzer = Analyzer(classifier, None, None, cfg)
    for i in range(3):
        analyzer.process(np.zeros((SR, 8), np.float32), SR, i * 0.1)

    loud = _burst71(60.0, seed=7)
    steady = np.repeat(loud[-4800:], 10, axis=0)

    # t=0.3: onset hop (before class_delay_s) -> immediate neutral direction marker
    _, ev0 = analyzer.process(loud, SR, 0.3)
    assert len(ev0) == 1 and ev0[0].cls == "Unknown" and ev0[0].stage == "direction"
    tid = ev0[0].id
    assert abs(ev0[0].az - 60.0) <= 15.0

    # t=0.4: noisy Gunshot 0.52 (< confirm_threshold) -> stays Unknown, no wrong icon shown
    _, ev1 = analyzer.process(steady, SR, 0.4)
    assert len(ev1) == 1 and ev1[0].cls == "Unknown" and ev1[0].id == tid and ev1[0].stage == "direction"

    # t=0.5: 1st Footstep 0.72 -> still waiting for 2nd confirming hop
    _, ev2 = analyzer.process(steady, SR, 0.5)
    assert len(ev2) == 1 and ev2[0].cls == "Unknown" and ev2[0].id == tid

    # t=0.6: 2nd Footstep 0.78 -> promoted in-place with SAME track ID
    _, ev3 = analyzer.process(steady, SR, 0.6)
    assert len(ev3) == 1 and ev3[0].cls == "Footstep" and ev3[0].id == tid and ev3[0].stage == "classified"


def test_class_gate_hysteresis():
    gate = ClassGate({"Gunshot": 0.4}, maintain_ratio=0.75)
    assert not gate.passes("Gunshot", 0.35)
    assert gate.passes_tracked("Gunshot", 0.35)
    assert not gate.passes_tracked("Gunshot", 0.25)


def test_muffled_score_detects_1500hz_lpf():
    rng = np.random.default_rng(42)
    broadband = rng.standard_normal(SR).astype(np.float32)
    sos = signal.butter(4, 1500.0, btype="low", fs=SR, output="sos")
    occluded = signal.sosfilt(sos, broadband).astype(np.float32)
    assert muffled_score(broadband, SR) < 0.25
    assert muffled_score(occluded, SR) > 0.65


def test_encode_optional_stage_and_muffled():
    ev = Event(5, "Unknown", 0.0, -45.0, 1.0, 0.5, stage="direction", muffled=0.8)
    msg = json.loads(encode([ev], "surround", 1.2))
    assert msg["events"][0]["cls"] == "Unknown"
    assert msg["events"][0]["stage"] == "direction"
    assert msg["events"][0]["muffled"] == pytest.approx(0.8)


def test_self_center_suppression():
    classifier = load_adapter("fake_classifier", FAKE, "cpu")
    cfg = AnalyzerConfig(suppress_self_center_db=-12.0, suppress_self_cone_deg=15.0)
    analyzer = Analyzer(classifier, None, None, cfg)
    for i in range(3):
        analyzer.process(np.zeros((SR, 8), np.float32), SR, i * 0.1)
    # Very loud sound dead ahead (0 deg, > -12 dBFS) is suppressed
    _, ev_center = analyzer.process(_burst71(0.0, amp=4.0, seed=3), SR, 0.3)
    assert ev_center == []
    # Loud sound off-axis (60 deg) is kept
    _, ev_side = analyzer.process(_burst71(60.0, amp=4.0, seed=4), SR, 0.9)
    assert len(ev_side) == 1 and abs(ev_side[0].az - 60.0) <= 15.0


def test_warmup_models_calls_adapters():
    clf = load_adapter("fake_classifier", FAKE, "cpu")
    sp = load_adapter("fake_spatial", FAKE, "cpu")
    warmup_models(clf, sp, sr=16000, runs=2)
    assert clf.calls == 2 and sp.calls == 1


def test_production_analyzer_json_loads_cleanly():
    cfg = load_config(Path(__file__).parents[1] / "analyzer.json")
    assert cfg.reference_db and "Gunshot" in cfg.reference_db
    assert cfg.class_thresholds and "Gunshot" in cfg.class_thresholds
    assert cfg.track_ttl_hops >= 1 and cfg.subtract_surround_bg and cfg.emit_muffled
