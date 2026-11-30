"""Non-ML baseline: azimuth from interaural time difference (GCC-PHAT) with level-difference fallbacks.

Stereo/binaural cannot separate front from back with ITD/ILD alone, so this returns a lateral angle in
[-90, 90] (front hemisphere). Amplitude-panned stereo has no ITD at all: both channels are in phase, the PHAT peak sits
at lag 0 at full height, so a zero ITD is read through the constant-power pan law instead. No class and no distance:
the fitted absolute level line is not portable across games, so the analyzer's session-relative level bins supply it.
"""
import numpy as np

HEAD_RADIUS = 0.0875  # m, average adult head (Woodworth model)
C = 343.0
# Woodworth: ITD = a/c * (theta + sin theta), theta = lateral angle
_THETA = np.linspace(0, np.pi / 2, 901)
_ITD = HEAD_RADIUS / C * (_THETA + np.sin(_THETA))
ILD_AT_90_DB = 12.0  # shortcut: generic >2 kHz ILD at 90 deg for broadband sound; calibrate per game if used for real
MIN_PEAK = 0.08  # PHAT peak below this = no reliable ITD (diffuse/reverberant chunk), fall back to ILD
PAN_ITD_S = 1.5 / 48000  # |ITD| under ~1.5 samples: no time cue, read the level ratio as a pan position
# log10(distance m) = DIST_A + DIST_B * chunk level dBFS, fitted on data_val (B ~ -1/20 = inverse-distance law).
# Offline evaluation only: it assumes sources levelled like gen_scenes.py (-26 dBFS at 1 m), so predict() leaves
# distance to the pipeline's per-session level bins.
DIST_A, DIST_B = -1.6696, -0.04998


def gcc_phat_itd(left, right, sr, max_tau=1.0e-3, band=(200.0, 4000.0)):
    """Seconds by which the right channel leads the left (+ = source on the right), and the PHAT peak height."""
    n = len(left)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    L = np.fft.rfft(left, nfft)
    R = np.fft.rfft(right, nfft)
    cross = L * np.conj(R)
    cross /= np.abs(cross) + 1e-12
    f = np.fft.rfftfreq(nfft, 1 / sr)
    cross[(f < band[0]) | (f > band[1])] = 0
    cc = np.fft.irfft(cross, nfft)
    m = int(max_tau * sr)
    cc = np.concatenate([cc[-m:], cc[: m + 1]])  # lags -m..m; peak at +lag means left is delayed
    k = int(np.argmax(cc))
    shift = 0.0
    if 0 < k < len(cc) - 1:  # parabolic sub-sample peak
        y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
        d = y0 - 2 * y1 + y2
        shift = 0.5 * (y0 - y2) / d if d != 0 else 0.0
    return (k - m + shift) / sr, float(cc[k] / (np.count_nonzero(cross) / len(cross) + 1e-12))


def ild_db(left, right, sr, fmin=2000.0):
    f = np.fft.rfftfreq(len(left), 1 / sr)
    sel = f >= fmin
    el = np.sum(np.abs(np.fft.rfft(left)[sel]) ** 2)
    er = np.sum(np.abs(np.fft.rfft(right)[sel]) ** 2)
    return float(10 * np.log10((er + 1e-20) / (el + 1e-20)))


def pan_lateral_deg(left, right):
    """Inverse of gen_scenes.pan_stereo (constant power, sin(az) = 4/pi * atan(R/L) - 1)."""
    t = np.arctan2(np.sqrt(np.sum(right ** 2)), np.sqrt(np.sum(left ** 2)))
    return float(np.degrees(np.arcsin(np.clip(4 / np.pi * t - 1, -1, 1))))


def level_distance_m(x):
    level = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-20)
    return float(np.clip(10 ** (DIST_A + DIST_B * level), 1.0, 40.0))


class Adapter:
    name = "gcc_phat_ild"

    def __init__(self, device="cpu"):
        pass  # numpy only; runs on the CPU whatever device is asked for

    def predict(self, audio, sr):
        x = np.asarray(audio, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] < 2:
            return {"class": None, "azimuth": None, "distance": None}
        left, right = x[:, 0], x[:, 1]
        itd, peak = gcc_phat_itd(left, right, sr)
        if peak < MIN_PEAK:
            az = float(np.clip(ild_db(left, right, sr) / ILD_AT_90_DB, -1, 1) * 90)
        elif abs(itd) < PAN_ITD_S:  # in phase: amplitude panning (or a source dead ahead, where this also gives ~0)
            az = pan_lateral_deg(left, right)
        else:
            theta = np.interp(min(abs(itd), _ITD[-1]), _ITD, _THETA)
            az = float(np.sign(itd) * np.degrees(theta))
        return {"class": None, "azimuth": az, "distance": None}
