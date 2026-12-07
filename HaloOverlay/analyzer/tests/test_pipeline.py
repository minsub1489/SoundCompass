import json
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from halo_analyzer.adapters import load_adapter
from halo_analyzer.distance import peak_db, power_db
from halo_analyzer.pipeline import Analyzer, AnalyzerConfig
from halo_analyzer.surround import LAYOUT_71
from synth import noise, pan_71

FAKE = Path(__file__).parent / "fake_modeleval"
SR = 48000


def make(spatial=True, **config):
    classifier = load_adapter("fake_classifier", FAKE, "cpu")
    spatial_adapter = load_adapter("fake_spatial", FAKE, "cpu") if spatial else None
    return Analyzer(classifier, spatial_adapter, "fake_spatial" if spatial else None, AnalyzerConfig(**config)), classifier, spatial_adapter


def burst(channels, az=120.0, seed=0):
    """1 s window: quiet, then a loud burst in the last 0.2 s."""
    mono = np.zeros(SR, np.float32)
    mono[-int(0.2 * SR):] = noise(0.2, seed=seed)
    if channels == 8:
        return pan_71(mono, az, LAYOUT_71)
    return np.repeat(mono[:, None], channels, axis=1)


def feed(analyzer, windows):
    return [analyzer.process(w, SR, i * 0.1) for i, w in enumerate(windows)]


def silence(channels, n=3):
    return [np.zeros((SR, channels), np.float32)] * n


def test_silence_emits_nothing():
    analyzer, classifier, _ = make()
    assert all(events == [] for _, events in feed(analyzer, silence(2, 30)))
    assert classifier.calls == 0


def test_surround_event():
    analyzer, _, _ = make(spatial=False)
    mode, events = feed(analyzer, silence(8) + [burst(8, 120.0)])[-1]
    assert mode == "surround" and len(events) == 1
    e = events[0]
    assert e.cls == "Door" and abs(e.az - 120.0) <= 10.0 and e.fb == 1.0


def test_stereo_folds_back():
    analyzer, _, _ = make()
    _, events = feed(analyzer, silence(2) + [burst(2)])[-1]
    assert len(events) == 1 and events[0].az == 30.0 and events[0].fb == 0.0


def test_stereo_trusted_fb():
    analyzer, _, _ = make(fb={"fake_spatial": 1.0})
    _, events = feed(analyzer, silence(2) + [burst(2)])[-1]
    assert events[0].az == 150.0 and events[0].fb == 1.0


def test_track_keeps_distance_bin():
    analyzer, _, _ = make(spatial=False, reference_db={"Door": -10.0})
    loud = burst(8, 60.0)
    results = feed(analyzer, silence(8) + [loud] + [loud * 0.05] * 4)
    tracked = [events[0] for _, events in results if events]
    assert len(tracked) == 5
    assert len({e.id for e in tracked}) == 1
    assert len({e.dist_bin for e in tracked}) == 1 and tracked[0].dist_bin is not None


def test_mode_follows_channels():
    analyzer, _, _ = make()
    modes = [mode for mode, _ in feed(analyzer, silence(2) + [burst(2)] + silence(8) + [burst(8)])]
    assert modes[3] == "stereo" and modes[-1] == "surround"


def test_mono_device():
    analyzer, _, spatial = make()
    _, events = feed(analyzer, silence(1) + [burst(1)])[-1]
    assert len(events) == 1 and events[0].az == 0.0 and events[0].fb == 0.0
    assert spatial.calls == 0


def test_level_clipped():
    analyzer, _, _ = make(spatial=False)
    square = np.sign(np.sin(np.linspace(0, 400 * np.pi, SR))).astype(np.float32)
    window = pan_71(square, 0.0, LAYOUT_71) * 1.5
    _, events = feed(analyzer, silence(8) + [window])[-1]
    assert events and events[0].level == 1.0


def test_cli_file_input(tmp_path):
    mono = np.zeros(int(2.0 * SR), np.float32)
    mono[SR:int(1.5 * SR)] = noise(0.5)
    path = tmp_path / "burst71.wav"
    sf.write(path, pan_71(mono, -90.0, LAYOUT_71), SR, subtype="FLOAT")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 47871))
        s.settimeout(0.5)
        proc = subprocess.Popen([sys.executable, "-m", "halo_analyzer", "--input", str(path), "--classifier", "fake_classifier",
                                 "--spatial", "none", "--modeleval", str(FAKE), "--ports", "47871"],
                                cwd=Path(__file__).parents[1])
        messages = []
        while proc.poll() is None:
            try:
                messages.append(json.loads(s.recv(65536)))
            except socket.timeout:
                pass
        assert proc.returncode == 0
    assert any(m["mode"] == "surround" and m["events"] for m in messages)


def test_rise_db_from_config():
    analyzer, _, _ = make(rise_db=30.0)
    assert analyzer.onset.rise_db == 30.0
    # Steady noise, then a +20 dB burst: onset at the default 9 dB, none at 30 dB.
    steady = np.random.default_rng(5).standard_normal((SR, 2)).astype(np.float32) * 0.01
    loud = steady.copy()
    loud[-int(0.2 * SR):] *= 10.0
    assert feed(analyzer, [steady] * 4 + [loud])[-1][1] == []
    default, _, _ = make()
    assert feed(default, [steady] * 4 + [loud])[-1][1] != []


def test_no_onset_only_continues_tracked_classes():
    classifier = load_adapter("fake_classifier", FAKE, "cpu")
    analyzer = Analyzer(classifier, None, None, AnalyzerConfig())
    window = burst(8, 40.0)
    assert [e.cls for e in feed(analyzer, silence(8) + [window])[-1][1]] == ["Door"]
    steady = np.repeat(window[-4800:], 10, axis=0)  # same level as the burst: once it is the background, no onset
    for i in range(40):  # the Door keeps playing until it is the gate's background
        assert [e.cls for e in analyzer.process(steady, SR, 1.0 + 0.1 * i)[1]] == ["Door"]
    assert not analyzer.onset.update(steady, SR)
    classifier.predict = lambda audio, sr: {"class": "Gunshot", "scores": {"Door": 0.8, "Gunshot": 0.9}}
    _, events = analyzer.process(steady, SR, 5.0)
    assert [e.cls for e in events] == ["Door"]


def test_late_classification_within_onset_grace():
    """The onset hop holds only 0.1 s of the new sound; its class may only pass a few hops later."""
    classifier = load_adapter("fake_classifier", FAKE, "cpu")
    analyzer = Analyzer(classifier, None, None, AnalyzerConfig(onset_grace_s=0.5))
    quiet = {"class": None, "scores": {"Door": 0.01}}
    classifier.predict = lambda audio, sr: quiet
    loud = burst(8, 40.0)
    steady = np.repeat(loud[-4800:], 10, axis=0)
    assert feed(analyzer, silence(8) + [loud])[-1][1] == []          # onset at t=0.3, class not sure yet
    classifier.predict = lambda audio, sr: {"class": "Door", "scores": {"Door": 0.9}}
    assert [e.cls for e in analyzer.process(steady, SR, 0.6)[1]] == ["Door"]  # 0.3 s after the onset: allowed


def test_no_new_class_after_grace():
    classifier = load_adapter("fake_classifier", FAKE, "cpu")
    analyzer = Analyzer(classifier, None, None, AnalyzerConfig(onset_grace_s=0.5))
    classifier.predict = lambda audio, sr: {"class": None, "scores": {"Door": 0.01}}
    loud = burst(8, 40.0)
    steady = np.repeat(loud[-4800:], 10, axis=0)
    feed(analyzer, silence(8) + [loud])
    for i in range(40):  # the sound keeps playing, unrecognised, until it is the gate's background
        analyzer.process(steady, SR, 0.4 + 0.1 * i)
    assert not analyzer.onset.update(steady, SR)
    classifier.predict = lambda audio, sr: {"class": "Door", "scores": {"Door": 0.9}}
    assert analyzer.process(steady, SR, 4.5)[1] == []                 # long after the last onset: too late


def test_head_adapter_list_result():
    """Trained heads return a list of dicts; every picked class of the mix becomes an event (mono device)."""
    classifier = load_adapter("fake_head_classifier", FAKE, "cpu")
    analyzer = Analyzer(classifier, None, None, AnalyzerConfig(default_threshold=0.5))
    _, events = feed(analyzer, silence(1) + [burst(1)])[-1]
    assert sorted(e.cls for e in events) == ["Door", "Voice"]


def test_surround_class_goes_with_its_direction():
    """Noise at +60 and a tone at -120 at once: each direction is classified on its own speakers."""
    classifier = load_adapter("fake_classifier", FAKE, "cpu")

    def by_sound(audio, sr):  # the tone is the Alarm, anything noisy the Door
        spectrum = np.abs(np.fft.rfft(audio[:, 0])) ** 2
        tonal = spectrum.max() / spectrum.sum() > 0.05  # steered tone: 0.2, steered noise: < 0.001
        return {"class": None, "scores": {"Alarm": 0.9 if tonal else 0.1, "Door": 0.1 if tonal else 0.9}}

    classifier.predict = by_sound
    analyzer = Analyzer(classifier, None, None, AnalyzerConfig(default_threshold=0.5))
    tail = np.zeros(SR, np.float32)
    tone = tail.copy()
    tail[-int(0.2 * SR):] = noise(0.2, seed=3)
    tone[-int(0.2 * SR):] = 0.3 * np.sin(2 * np.pi * 1000.0 * np.arange(int(0.2 * SR)) / SR)
    window = pan_71(tail, 60.0, LAYOUT_71) + pan_71(tone, -120.0, LAYOUT_71)
    _, events = feed(analyzer, silence(8) + [window])[-1]
    got = {e.cls: e.az for e in events}
    assert set(got) == {"Door", "Alarm"}
    assert abs(got["Door"] - 60.0) <= 15.0 and abs((got["Alarm"] + 120.0 + 180.0) % 360.0 - 180.0) <= 15.0


def test_inaudible_tail_ends_the_track():
    analyzer, classifier, _ = make(spatial=False)
    loud = burst(8, 40.0)
    assert feed(analyzer, silence(8) + [loud])[-1][1] != []
    calls = classifier.calls
    tail = loud * 10 ** (-80 / 20)  # same sound 80 dB down: far below the -75 dBFS floor
    assert analyzer.process(tail, SR, 0.4)[1] == []
    assert classifier.calls == calls and not analyzer.active


def test_class_delay_waits_after_onset():
    analyzer, classifier, _ = make(spatial=False, class_delay_s=0.2)
    loud = burst(8, 40.0)
    assert feed(analyzer, silence(8) + [loud])[-1][1] == []         # onset at t=0.3: too early to name the class
    assert classifier.calls == 0
    steady = np.repeat(loud[-4800:], 10, axis=0)
    assert analyzer.process(steady, SR, 0.4)[1] == []
    assert [e.cls for e in analyzer.process(steady, SR, 0.5)[1]] == ["Door"]


def test_onsets_inside_grace_do_not_push_the_decision_back():
    analyzer, _, _ = make(spatial=False, class_delay_s=0.2)
    feed(analyzer, silence(8) + [burst(8, 40.0)])                     # onset at t=0.3
    louder = burst(8, 40.0, seed=1) * 8.0                             # another onset at t=0.4, inside the grace
    assert analyzer.onset.update(louder, SR)
    assert analyzer.process(louder * 8.0, SR, 0.5)[1] != []           # still due at 0.3 + 0.2


def test_new_sound_is_classified_from_its_onset():
    """The classifier gets the audio since the onset at the front of the window, like the training chunks."""
    classifier = load_adapter("fake_classifier", FAKE, "cpu")
    seen = []
    classifier.predict = lambda audio, sr: seen.append(audio.copy()) or {"class": "Door", "scores": {"Door": 0.9}}
    analyzer = Analyzer(classifier, None, None, AnalyzerConfig())
    feed(analyzer, silence(1) + [burst(1)])                           # onset at t=0.1, burst in the last 0.2 s
    clip = seen[-1][:, 0]
    n = int(0.15 * SR)
    assert np.abs(clip[:n]).max() > 0 and not clip[n:].any()          # last 0.15 s moved to the front, rest zero


def test_class_map_renames_model_labels():
    """A model with its own labels: the class and its direction both go through class_map."""
    analyzer, classifier, spatial = make(fb={"fake_spatial": 1.0}, class_map={"Hiss": "Throwable"})
    classifier.predict = lambda audio, sr: {"class": "Hiss", "scores": {"Hiss": 0.9}}
    spatial.predict = lambda audio, sr: [{"class": "Hiss", "azimuth": -60.0, "distance": None}]
    _, events = feed(analyzer, silence(2) + [burst(2)])[-1]
    assert [(e.cls, e.az) for e in events] == [("Throwable", -60.0)]


def test_stereo_multi_event_and_level_distance():
    """With gcc_phat returning distance=None and fallback reuse in _directions, stereo emits multiple events + LevelDistance."""
    classifier = load_adapter("fake_head_classifier", FAKE, "cpu")
    gcc = load_adapter("gcc_phat", FAKE, "cpu")
    cfg = AnalyzerConfig(default_threshold=0.5, max_events=3, reference_db={"Door": -10.0, "Voice": -10.0})
    analyzer = Analyzer(classifier, gcc, "gcc_phat", cfg)
    sig = noise(0.2, seed=4)
    win = np.zeros((SR, 2), np.float32)
    win[-len(sig):, 0] = sig * 0.1
    win[-len(sig):, 1] = sig * 0.9
    _, events = feed(analyzer, silence(2) + [win])[-1]
    assert sorted(e.cls for e in events) == ["Door", "Voice"]
    assert all(e.dist_src == "level" and e.dist_bin is not None and e.dist_m is None for e in events)
    assert all(e.az > 30.0 for e in events)


def test_stereo_direction_uses_onset_slice_not_stale_window():
    """A loud older sound on the left must not hijack gcc_phat direction for a new sound on the right."""
    classifier = load_adapter("fake_classifier", FAKE, "cpu")
    gcc = load_adapter("gcc_phat", FAKE, "cpu")
    analyzer = Analyzer(classifier, gcc, "gcc_phat", AnalyzerConfig())
    old_left = noise(0.7, seed=10)
    new_right = noise(0.2, seed=11)
    win = np.zeros((SR, 2), np.float32)
    win[:len(old_left), 0] = old_left * 0.9
    win[:len(old_left), 1] = old_left * 0.05
    win[-len(new_right):, 0] = new_right * 0.05
    win[-len(new_right):, 1] = new_right * 0.9
    _, events = feed(analyzer, silence(2) + [win])[-1]
    assert len(events) == 1 and events[0].az > 30.0


def test_surround_batched_and_isolated_peak_db():
    """Surround uses predict_batch when multiple peaks exist and isolates LevelDistance loudness per steered peak."""
    class BatchClassifier:
        def __init__(self):
            self.batch_calls = 0

        def predict_batch(self, audios, sr):
            self.batch_calls += 1
            out = []
            for a in audios:
                spectrum = np.abs(np.fft.rfft(a[:, 0])) ** 2
                tonal = spectrum.max() / (spectrum.sum() + 1e-12) > 0.05
                out.append({"class": None, "scores": {"Alarm": 0.9 if tonal else 0.1, "Door": 0.1 if tonal else 0.9}})
            return out

        def predict(self, audio, sr):
            return self.predict_batch([audio], sr)[0]

    clf = BatchClassifier()
    cfg = AnalyzerConfig(default_threshold=0.5, reference_db={"Door": -10.0, "Alarm": -10.0})
    analyzer = Analyzer(clf, None, None, cfg)
    loud_noise = np.zeros(SR, np.float32)
    loud_noise[-int(0.2 * SR):] = noise(0.2, seed=3, band=(100, 1000)) * 1.5
    quiet_tone = np.zeros(SR, np.float32)
    quiet_tone[-int(0.2 * SR):] = 0.16 * np.sin(2 * np.pi * 6000.0 * np.arange(int(0.2 * SR)) / SR)
    window = pan_71(loud_noise, 60.0, LAYOUT_71) + pan_71(quiet_tone, -120.0, LAYOUT_71)
    _, events = feed(analyzer, silence(8) + [window])[-1]
    assert clf.batch_calls >= 1
    by_cls = {e.cls: e for e in events}
    assert set(by_cls) == {"Door", "Alarm"}
    assert by_cls["Door"].dist_bin == "near"
    assert by_cls["Alarm"].dist_bin == "mid"


def test_level_distance_continuous_update_after_min_obs():
    """Active tracks with dist_bin=None populate dist_bin as soon as min_obs=3 is reached."""
    classifier = load_adapter("fake_classifier", FAKE, "cpu")
    analyzer = Analyzer(classifier, None, None, AnalyzerConfig(tracker_grace_hops=0))
    mono_low = np.zeros(SR, np.float32)
    mono_low[-int(0.2 * SR):] = noise(0.2, seed=1, band=(200, 800))
    b1 = pan_71(mono_low, 30.0, LAYOUT_71)
    # Track 1 (obs 1) -> expires after silence
    _, ev1 = feed(analyzer, silence(8) + [b1])[-1]
    assert len(ev1) == 1 and ev1[0].dist_bin is None
    for k in range(3):
        analyzer.process(np.zeros((SR, 8), np.float32), SR, 0.4 + 0.1 * k)
    # Track 2 at 30 deg (obs 2) -> initially None
    _, ev2 = analyzer.process(b1, SR, 0.8)
    assert len(ev2) == 1 and ev2[0].dist_bin is None
    tid2 = ev2[0].id
    # Track 2 continues while a second non-overlapping-band Door burst appears at -120 deg (obs 3): both get dist_bin!
    mono_high = np.zeros(SR, np.float32)
    mono_high[-int(0.2 * SR):] = noise(0.2, seed=2, band=(4000, 9000))
    b2 = b1 + pan_71(mono_high, -120.0, LAYOUT_71)
    _, ev3 = analyzer.process(b2, SR, 0.9)
    by_id = {e.id: e for e in ev3}
    assert tid2 in by_id and by_id[tid2].dist_bin is not None


def test_emit_pending_during_class_delay():
    analyzer, classifier, _ = make(spatial=False, class_delay_s=0.2, emit_pending=True)
    loud = burst(8, 60.0)
    _, ev0 = feed(analyzer, silence(8) + [loud])[-1]
    assert len(ev0) == 1 and ev0[0].pending and ev0[0].cls == "Other" and ev0[0].conf == 0.0
    assert abs(ev0[0].az - 60.0) <= 10.0 and classifier.calls == 0
    steady = np.repeat(loud[-4800:], 10, axis=0)
    _, ev1 = analyzer.process(steady, SR, 0.4)
    assert len(ev1) == 1 and ev1[0].pending and classifier.calls == 0
    _, ev2 = analyzer.process(steady, SR, 0.5)
    assert len(ev2) == 1 and not ev2[0].pending and ev2[0].cls == "Door" and classifier.calls == 1


def test_secondary_onset_reanchors_without_pushing_new_from():
    import pytest

    analyzer, _, _ = make(spatial=False, class_delay_s=0.2)
    feed(analyzer, silence(8) + [burst(8, 40.0)])
    assert analyzer.onset_t == pytest.approx(0.3) and analyzer.new_from == pytest.approx(0.5)
    louder = burst(8, 40.0, seed=1) * 8.0
    analyzer.process(louder, SR, 0.4)
    assert analyzer.onset_t == pytest.approx(0.4) and analyzer.new_from == pytest.approx(0.5)
    _, events = analyzer.process(louder, SR, 0.5)
    assert len(events) == 1 and events[0].cls == "Door"


def test_stereo_subband_multisource_separation():
    classifier = load_adapter("fake_classifier", FAKE, "cpu")
    gcc = load_adapter("gcc_phat", FAKE, "cpu")

    def by_freq(audio, sr):
        sp = np.abs(np.fft.rfft(audio[:, 0])) ** 2
        f = np.fft.rfftfreq(len(audio), 1.0 / sr)
        low_e = sp[(f >= 200) & (f < 1000)].sum()
        high_e = sp[(f >= 2000) & (f < 5000)].sum()
        return {"class": None, "scores": {"Door": 0.9 if low_e > high_e else 0.1,
                                          "Alarm": 0.9 if high_e > low_e else 0.1}}

    classifier.predict = by_freq
    analyzer = Analyzer(classifier, gcc, "gcc_phat", AnalyzerConfig(default_threshold=0.5))
    n = int(0.2 * SR)
    t = np.arange(n) / SR
    low = np.sin(2 * np.pi * 450.0 * t).astype(np.float32) * 0.5
    high = np.sin(2 * np.pi * 3200.0 * t).astype(np.float32) * 0.5
    win = np.zeros((SR, 2), np.float32)
    win[-n:, 0] = low * 0.9 + high * 0.05
    win[-n:, 1] = low * 0.05 + high * 0.9
    _, events = feed(analyzer, silence(2) + [win])[-1]
    got = {e.cls: e.az for e in events}
    assert set(got) == {"Door", "Alarm"}
    assert got["Door"] < -20.0 and got["Alarm"] > 20.0


def test_onsets_inside_grace_do_not_extend_the_new_class_window():
    """Repeated transients within one grace must not keep the new-class window open forever."""
    classifier = load_adapter("fake_classifier", FAKE, "cpu")
    analyzer = Analyzer(classifier, None, None, AnalyzerConfig(onset_grace_s=0.5))
    now = {"t": 0.3}
    analyzer.onset.update = lambda window, sr: now["t"] < 0.8  # an onset on every hop of the burst
    loud = burst(8, 40.0)
    assert [e.cls for e in analyzer.process(loud, SR, 0.3)[1]] == ["Door"]  # grace until t=0.8
    for t in (0.4, 0.5, 0.6, 0.7):  # more onsets inside the same grace must not extend it
        now["t"] = t
        analyzer.process(loud, SR, t)
    classifier.predict = lambda audio, sr: {"class": "Gunshot", "scores": {"Gunshot": 0.9, "Door": 0.1}}
    now["t"] = 0.9  # past the original grace, no new onset on this hop
    assert analyzer.process(loud, SR, 0.9)[1] == []


def test_gcc_phat_leaves_distance_to_the_level_bins():
    """The built-in GCC-PHAT baseline has no real distance, so the session level bins must run."""
    classifier = load_adapter("fake_classifier", FAKE, "cpu")
    spatial = load_adapter("gcc_phat", FAKE, "cpu")
    analyzer = Analyzer(classifier, spatial, "gcc_phat", AnalyzerConfig())
    windows = [window for _ in range(4) for window in silence(2) + [burst(2)]]
    events = [event for _, found in feed(analyzer, windows) for event in found]
    assert len(events) == 4
    assert events[-1].dist_m is None
    assert events[-1].dist_src == "level" and events[-1].dist_bin is not None


def test_spatial_model_distance_still_wins():
    classifier = load_adapter("fake_classifier", FAKE, "cpu")
    spatial = load_adapter("fake_spatial", FAKE, "cpu")
    spatial.predict = lambda audio, sr: [{"class": "Door", "azimuth": 150.0, "distance": 7.5}]
    analyzer = Analyzer(classifier, spatial, "fake_spatial", AnalyzerConfig(fb={"fake_spatial": 1.0}))
    _, events = feed(analyzer, silence(2) + [burst(2)])[-1]
    assert len(events) == 1
    assert (events[0].dist_m, events[0].dist_src, events[0].dist_bin) == (7.5, "model", None)


def test_level_reference_uses_prior_events_only():
    """The current event must not lower its own reference: the first three observations cannot produce a bin."""
    analyzer, _, _ = make(spatial=False)  # no reference_db defaults
    windows = [window for _ in range(4) for window in silence(8) + [burst(8, 40.0)]]
    events = [event for _, found in feed(analyzer, windows) for event in found]
    assert len(events) == 4
    assert [event.dist_bin for event in events[:3]] == [None, None, None]
    assert events[3].dist_bin is not None


def test_8ch_single_speaker_uses_summed_channel_power():
    """Level and distance must both sum channel power, not average it away on an 8-channel device."""
    analyzer, _, _ = make(spatial=False)
    window = np.zeros((SR, 8), np.float32)
    window[:, 0] = 0.5 * np.sin(2 * np.pi * 1000.0 * np.arange(SR) / SR)  # one speaker only
    _, events = feed(analyzer, silence(8) + [window])[-1]
    assert len(events) == 1
    assert events[0].level == pytest.approx((power_db(window) + 60.0) / 60.0, abs=1e-6)
    assert peak_db(window, SR) == pytest.approx(power_db(window), abs=0.5)


def test_missing_config_warns_and_uses_defaults(tmp_path, capsys, monkeypatch):
    import halo_analyzer.__main__ as main_mod

    monkeypatch.setattr(main_mod, "DEFAULT_CONFIG", tmp_path / "missing.json")
    config = main_mod.load_config(None)
    assert config.default_threshold == AnalyzerConfig().default_threshold
    assert "using defaults" in capsys.readouterr().err


def test_missing_wav_exits_with_a_message(tmp_path, capsys):
    from halo_analyzer.__main__ import main

    code = main(["--input", str(tmp_path / "missing.wav"), "--classifier", "fake_classifier",
                 "--spatial", "none", "--modeleval", str(FAKE), "--ports", "47879"])
    assert code != 0
    assert "missing.wav" in capsys.readouterr().err
