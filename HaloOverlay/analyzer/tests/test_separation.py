import numpy as np

from halo_analyzer.adapters import load_adapter
from halo_analyzer.gate import OnsetGate
from halo_analyzer.pipeline import Analyzer, AnalyzerConfig
from halo_analyzer.separation import extract_foreground_wiener, separate_stereo_tf, separate_surround_tf
from halo_analyzer.surround import LAYOUT_71, steer

SR = 48000


def _band_power_ratio_db(sig: np.ndarray, sr: int, target_hz: float, interf_hz: float) -> float:
    x = sig.ravel().astype(np.float64) * np.hanning(len(sig))
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    p = np.abs(np.fft.rfft(x)) ** 2
    p_t = float(p[np.abs(f - target_hz) <= 40.0].sum()) + 1e-12
    p_i = float(p[np.abs(f - interf_hz) <= 40.0].sum()) + 1e-12
    return float(10.0 * np.log10(p_t / p_i))


def _pan_71(mono: np.ndarray, az_deg: float) -> np.ndarray:
    out = np.zeros((len(mono), 8), dtype=np.float32)
    gains = np.zeros(8, dtype=np.float32)
    for ch, ang in LAYOUT_71.items():
        if ang is not None:
            gains[ch] = max(0.0, float(np.cos(np.radians((ang - az_deg + 180.0) % 360.0 - 180.0)))) ** 4.0
    gains /= float(np.sqrt((gains ** 2).sum()) + 1e-9)
    for ch in range(8):
        out[:, ch] = mono * gains[ch]
    return out


def test_separate_stereo_tf_isolates_overlapping_sources():
    n = SR
    t = np.arange(n, dtype=np.float32) / SR
    s_left = 0.3 * np.sin(2 * np.pi * 440.0 * t)
    s_right = 0.3 * np.sin(2 * np.pi * 1700.0 * t)

    # Mix: -65 deg pan + ITD shift on left, +65 deg pan on right
    th_l = np.radians((-65.0 + 90.0) * 0.5)
    th_r = np.radians((65.0 + 90.0) * 0.5)
    mix = np.zeros((n, 2), dtype=np.float32)
    mix[:, 0] = np.cos(th_l) * s_left + np.cos(th_r) * s_right
    mix[:, 1] = np.sin(th_l) * s_left + np.sin(th_r) * s_right

    raw_ratio_l = _band_power_ratio_db(mix.mean(axis=1), SR, 440.0, 1700.0)
    sep = separate_stereo_tf(mix, SR, [-65.0, 65.0])
    assert len(sep) == 2
    for w in sep:
        assert w.shape == (n, 1) and w.dtype == np.float32

    iso_left = _band_power_ratio_db(sep[0], SR, 440.0, 1700.0)
    iso_right = _band_power_ratio_db(sep[1], SR, 1700.0, 440.0)
    assert iso_left - raw_ratio_l >= 12.0
    assert iso_right >= 12.0


def test_separate_surround_tf_beats_linear_steer_on_71_overlap():
    n = SR
    t = np.arange(n, dtype=np.float32) / SR
    s1 = 0.3 * np.sin(2 * np.pi * 520.0 * t)
    s2 = 0.3 * np.sin(2 * np.pi * 2100.0 * t)
    # Adjacent -30 deg and +30 deg overlap substantially under linear speaker steer
    mix = _pan_71(s1, -30.0) + _pan_71(s2, 30.0)

    lin_1 = _band_power_ratio_db(steer(mix, -30.0), SR, 520.0, 2100.0)
    lin_2 = _band_power_ratio_db(steer(mix, 30.0), SR, 2100.0, 520.0)
    sep = separate_surround_tf(mix, SR, [-30.0, 30.0])
    assert len(sep) == 2
    assert sep[0].shape == (n, 1) and sep[0].dtype == np.float32

    tf_1 = _band_power_ratio_db(sep[0], SR, 520.0, 2100.0)
    tf_2 = _band_power_ratio_db(sep[1], SR, 2100.0, 520.0)
    assert tf_1 > lin_1 + 4.0
    assert tf_2 > lin_2 + 4.0


def test_extract_foreground_wiener_noise_and_clean_passthrough():
    rng = np.random.default_rng(4)
    n = SR
    t = np.arange(n, dtype=np.float32) / SR

    # Clean transient surrounded by silence stays virtually untouched
    clean = np.zeros(n, dtype=np.float32)
    clean[10000:14800] = 0.4 * np.sin(2 * np.pi * 880.0 * t[:4800])
    out_clean = extract_foreground_wiener(clean, SR, bg_spectrum=None)
    assert out_clean.shape == (n,) and out_clean.dtype == np.float32
    assert float(np.corrcoef(clean, out_clean)[0, 1]) > 0.995

    # Steady noise + tone burst: explicit background spectrum yields >= +6 dB SNR gain
    noise_bg = rng.normal(0, 0.08, n).astype(np.float32)
    fg_sig = np.zeros(n, dtype=np.float32)
    fg_sig[24000:36000] = 0.25 * np.sin(2 * np.pi * 1200.0 * t[:12000])
    gate = OnsetGate(hop_s=0.1)
    for k in range(8):
        blk = noise_bg[k * 4800:(k + 1) * 4800]
        if k < 5:
            assert gate.background_spectrum() is None
        gate.update(np.pad(blk, (SR - len(blk), 0)), SR)
    bg_spec = gate.background_spectrum()
    assert bg_spec is not None and np.all(bg_spec >= 0.0)

    noisy = fg_sig + noise_bg
    denoised = extract_foreground_wiener(noisy[:, None], SR, bg_spectrum=bg_spec)
    assert denoised.shape == (n, 1)

    snr_before = 10.0 * np.log10(np.mean(fg_sig ** 2) / (np.mean((noisy - fg_sig) ** 2) + 1e-12))
    snr_after = 10.0 * np.log10(np.mean(fg_sig ** 2) / (np.mean((denoised[:, 0] - fg_sig) ** 2) + 1e-12))
    assert snr_after - snr_before >= 5.0


def test_pipeline_integration_with_separation_and_bg_subtraction(tmp_path):
    from pathlib import Path

    fake = Path(__file__).parent / "fake_modeleval"
    clf = load_adapter("fake_classifier", fake, "cpu")
    spa = load_adapter("gcc_phat", fake, "cpu")
    cfg = AnalyzerConfig(spatial_separation=True, bg_subtraction=True, bg_sub_mode="fuse")
    an = Analyzer(clf, spa, "gcc_phat", cfg)

    rng = np.random.default_rng(9)
    bg = rng.normal(0, 0.01, (SR, 8)).astype(np.float32)
    for k in range(6):
        an.process(bg, SR, k * 0.1)
    assert an.onset.background_spectrum() is not None

    # Overlapping 7.1 burst at -90 and +90 deg
    t = np.arange(int(0.2 * SR), dtype=np.float32) / SR
    b1 = np.zeros(SR, dtype=np.float32)
    b2 = np.zeros(SR, dtype=np.float32)
    b1[-len(t):] = 0.4 * np.sin(2 * np.pi * 600.0 * t)
    b2[-len(t):] = 0.4 * np.sin(2 * np.pi * 2400.0 * t)
    mix = bg + _pan_71(b1, -90.0) + _pan_71(b2, 90.0)

    mode, events = an.process(mix, SR, 0.6)
    assert mode == "surround"
    assert len(events) >= 1
