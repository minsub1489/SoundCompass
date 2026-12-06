import numpy as np
import pytest

from halo_analyzer.surround import LAYOUT_51, LAYOUT_71, layout_for, steer, surround_peaks
from synth import noise, pan_71


def err(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


@pytest.mark.parametrize("az", [0.0, 45.0, 90.0, 120.0, -135.0, 180.0])
def test_single_source_angles(az):
    peaks = surround_peaks(pan_71(noise(), az, LAYOUT_71), 48000)
    assert peaks and err(peaks[0][0], az) <= 10.0


def test_51_rear():
    peaks = surround_peaks(pan_71(noise(), 110.0, LAYOUT_51), 48000)
    assert peaks and err(peaks[0][0], 110.0) <= 10.0


def test_steer_keeps_the_facing_source():
    a, b = noise(seed=1), noise(seed=2)
    mix = pan_71(a, 60.0, LAYOUT_71) + pan_71(b, -120.0, LAYOUT_71)
    toward_a, toward_b = steer(mix, 60.0)[:, 0], steer(mix, -120.0)[:, 0]
    assert steer(mix, 60.0).shape == (len(a), 1)
    assert abs(np.corrcoef(toward_a, a)[0, 1]) > 0.99 and abs(np.corrcoef(toward_a, b)[0, 1]) < 0.05
    assert abs(np.corrcoef(toward_b, b)[0, 1]) > 0.99 and abs(np.corrcoef(toward_b, a)[0, 1]) < 0.05


def test_two_sources_two_peaks():
    low = pan_71(noise(seed=1, band=(100, 1000)), -90.0, LAYOUT_71)
    high = pan_71(noise(seed=2, band=(4000, 12000)), 60.0, LAYOUT_71)
    peaks = surround_peaks(low + high, 48000)
    assert len(peaks) >= 2
    found = sorted(p[0] for p in peaks[:2])
    assert err(found[0], -90.0) <= 15.0 and err(found[1], 60.0) <= 15.0


def test_silence():
    assert surround_peaks(np.zeros((48000, 8), np.float32), 48000) == []


@pytest.mark.parametrize("sr", [44100, 96000])
def test_sample_rate_independent(sr):
    peaks = surround_peaks(pan_71(noise(sr=sr), 90.0, LAYOUT_71), sr)
    assert peaks and err(peaks[0][0], 90.0) <= 10.0


def test_lfe_ignored():
    x = np.zeros((48000, 8), np.float32)
    x[:, 3] = noise()
    assert surround_peaks(x, 48000) == []


def test_layout_for():
    assert layout_for(8) is LAYOUT_71 and layout_for(6) is LAYOUT_51
    assert layout_for(2) is None


def test_surround_peaks_angular_nms_deduplicates_plateau():
    rng = np.random.default_rng(0)
    win8 = np.zeros((48000, 8), np.float32)
    for ch, band in ((6, (200, 800)), (2, (1500, 3000)), (5, (4000, 9000))):
        sig = rng.standard_normal(48000).astype(np.float32)
        sp = np.fft.rfft(sig)
        f = np.fft.rfftfreq(48000, 1 / 48000)
        sp[(f < band[0]) | (f > band[1])] = 0
        win8[-9600:, ch] = np.fft.irfft(sp, 48000)[-9600:] * 0.4
    peaks = surround_peaks(win8[-9600:], 48000)
    for i, (az_a, _) in enumerate(peaks):
        for az_b, _ in peaks[i + 1:]:
            assert abs((az_a - az_b + 180.0) % 360.0 - 180.0) >= 15.0
