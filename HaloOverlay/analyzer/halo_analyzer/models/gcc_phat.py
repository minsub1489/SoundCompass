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


def _gcc_phat_spectra(left, right, sr, max_tau=1.0e-3, band=(200.0, 4000.0)):
    """ITD, PHAT peak height, and reusable FFT spectra/frequencies."""
    n = len(left)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    L = np.fft.rfft(left, nfft)
    R = np.fft.rfft(right, nfft)
    cross = L * np.conj(R)
    cross /= np.abs(cross) + 1e-12
    f = np.fft.rfftfreq(nfft, 1 / sr)
    cross[(f < band[0]) | (f > band[1])] = 0
    cc = np.fft.irfft(cross, nfft)
    m = max(1, int(max_tau * sr))
    cc = np.concatenate([cc[-m:], cc[: m + 1]])  # lags -m..m; peak at +lag means left is delayed
    k = int(np.argmax(cc))
    shift = 0.0
    if 0 < k < len(cc) - 1:  # parabolic sub-sample peak
        y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
        d = y0 - 2 * y1 + y2
        shift = 0.5 * (y0 - y2) / d if d != 0 else 0.0
    itd = (k - m + shift) / sr
    peak = float(cc[k] / (np.count_nonzero(cross) / len(cross) + 1e-12))
    return itd, peak, L, R, f


def gcc_phat_itd(left, right, sr, max_tau=1.0e-3, band=(200.0, 4000.0)):
    """Seconds by which the right channel leads the left (+ = source on the right), and the PHAT peak height."""
    itd, peak, _, _, _ = _gcc_phat_spectra(left, right, sr, max_tau=max_tau, band=band)
    return itd, peak


def _ild_from_spectra(L, R, f, fmin=2000.0):
    sel = f >= fmin
    el = np.sum(np.abs(L[sel]) ** 2)
    er = np.sum(np.abs(R[sel]) ** 2)
    return float(10 * np.log10((er + 1e-20) / (el + 1e-20)))


def ild_db(left, right, sr, fmin=2000.0):
    f = np.fft.rfftfreq(len(left), 1 / sr)
    return _ild_from_spectra(np.fft.rfft(left), np.fft.rfft(right), f, fmin=fmin)


def pan_lateral_deg(left, right):
    """Inverse of gen_scenes.pan_stereo (constant power, sin(az) = 4/pi * atan(R/L) - 1)."""
    t = np.arctan2(np.sqrt(np.sum(right ** 2)), np.sqrt(np.sum(left ** 2)))
    return float(np.degrees(np.arcsin(np.clip(4 / np.pi * t - 1, -1, 1))))


def level_distance_m(x):
    level = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-20)
    return float(np.clip(10 ** (DIST_A + DIST_B * level), 1.0, 40.0))


def _azimuth_from_cues(itd: float, peak: float, ild: float, left, right, sr: int) -> float:
    pan_itd_s = 1.5 / sr
    if peak < MIN_PEAK:
        return float(np.clip(ild / ILD_AT_90_DB, -1, 1) * 90)
    if abs(itd) < pan_itd_s:  # in phase: amplitude panning (or a source dead ahead, where this also gives ~0)
        return pan_lateral_deg(left, right)
    theta = np.interp(min(abs(itd), _ITD[-1]), _ITD, _THETA)
    return float(np.sign(itd) * np.degrees(theta))


def gcc_phat_subband_peaks(left, right, sr: int, max_peaks: int = 3, band=(200.0, 4000.0),
                           n_bands: int = 12, min_share: float = 0.15, nms_deg: float = 20.0) -> list[tuple[float, float]]:
    """Estimate up to max_peaks lateral azimuths [-90, 90] in stereo via sub-band cross-power & level cues."""
    n = len(left)
    if n < 16 or sr <= 0:
        return []
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    L = np.fft.rfft(left, nfft)
    R = np.fft.rfft(right, nfft)
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    cross = L * np.conj(R)
    norm_cross = cross / (np.abs(cross) + 1e-12)
    pow_l = L.real ** 2 + L.imag ** 2
    pow_r = R.real ** 2 + R.imag ** 2

    hi_itd = min(band[1], 0.45 * sr)
    if hi_itd <= band[0]:
        return []
    edges = np.geomspace(band[0], hi_itd, n_bands + 1)
    band_defs: list[tuple[np.ndarray, bool]] = [((f >= lo) & (f < hi), True) for lo, hi in zip(edges[:-1], edges[1:])]
    hi_ild = min(12000.0, 0.45 * sr)
    if hi_ild > 4500.0:
        band_defs.append(((f >= 4000.0) & (f < 7500.0), False))
        band_defs.append(((f >= 7500.0) & (f < hi_ild), False))

    itd_sels = [sel for sel, use_itd in band_defs if use_itd and np.any(sel)]
    m = max(1, int(1.0e-3 * sr))
    cc_bands = None
    if itd_sels:
        masked = np.zeros((len(itd_sels), len(f)), dtype=norm_cross.dtype)
        for idx_b, sel in enumerate(itd_sels):
            masked[idx_b, sel] = norm_cross[sel]
        cc_all = np.fft.irfft(masked, nfft, axis=1)
        cc_bands = np.concatenate([cc_all[:, -m:], cc_all[:, : m + 1]], axis=1)

    az_list, w_list = [], []
    itd_idx = 0
    pan_itd_s = 1.5 / sr
    for sel, use_itd in band_defs:
        if not np.any(sel):
            continue
        el = float(np.sum(pow_l[sel]))
        er = float(np.sum(pow_r[sel]))
        eb = el + er
        if use_itd:
            cc = cc_bands[itd_idx]
            n_active = int(np.count_nonzero(sel))
            itd_idx += 1
            if eb <= 1e-20:
                continue
            k = int(np.argmax(cc))
            shift = 0.0
            if 0 < k < len(cc) - 1:
                y0, y1, y2 = cc[k - 1], cc[k], cc[k + 1]
                d = y0 - 2 * y1 + y2
                shift = 0.5 * (y0 - y2) / d if d != 0 else 0.0
            itd_b = (k - m + shift) / sr
            peak_b = float(cc[k] / (n_active / len(f) + 1e-12))
            if peak_b < MIN_PEAK:
                ild_b = 10.0 * np.log10((er + 1e-20) / (el + 1e-20))
                az_b = float(np.clip(ild_b / ILD_AT_90_DB, -1, 1) * 90.0)
            elif abs(itd_b) < pan_itd_s:
                t = np.arctan2(np.sqrt(er), np.sqrt(el))
                az_b = float(np.degrees(np.arcsin(np.clip(4 / np.pi * t - 1, -1, 1))))
            else:
                theta = np.interp(min(abs(itd_b), _ITD[-1]), _ITD, _THETA)
                az_b = float(np.sign(itd_b) * np.degrees(theta))
        else:
            if eb <= 1e-20:
                continue
            t = np.arctan2(np.sqrt(er), np.sqrt(el))
            az_b = float(np.degrees(np.arcsin(np.clip(4 / np.pi * t - 1, -1, 1))))
        az_list.append(az_b)
        w_list.append(eb)

    if not w_list:
        return []
    az_arr = np.asarray(az_list, dtype=np.float64)
    w_arr = np.asarray(w_list, dtype=np.float64)
    total = float(w_arr.sum())
    if total <= 1e-20:
        return []

    bins = 36
    bin_idx = np.clip(np.floor((az_arr + 90.0) / (180.0 / bins)).astype(int), 0, bins - 1)
    hist = np.bincount(bin_idx, weights=w_arr, minlength=bins)
    smooth = np.convolve(hist, np.ones(3, dtype=np.float64), mode="same")
    peaks = [i for i in range(bins)
             if (i == 0 or smooth[i] >= smooth[i - 1]) and (i == bins - 1 or smooth[i] > smooth[i + 1])
             and hist[max(0, i - 1):min(bins, i + 2)].sum() >= min_share * total]
    peaks.sort(key=lambda i: -smooth[i])

    out: list[tuple[float, float]] = []
    for i in peaks:
        lo_i, hi_i = max(0, i - 1), min(bins, i + 2)
        i = max(range(lo_i, hi_i), key=lambda j: hist[j])
        centre = -90.0 + (i + 0.5) * 180.0 / bins
        near = np.abs(az_arr - centre) <= 12.5
        w = w_arr[near]
        if w.sum() <= 0:
            continue
        mean_az = float((w * az_arr[near]).sum() / w.sum())
        if any(abs(mean_az - prev_az) < nms_deg for prev_az, _ in out):
            continue
        out.append((mean_az, float(w.sum() / total)))
        if len(out) >= max_peaks:
            break
    return out


class Adapter:
    name = "gcc_phat_ild"

    def __init__(self, device="cpu"):
        pass  # numpy only; runs on the CPU whatever device is asked for

    def predict(self, audio, sr):
        x = np.asarray(audio, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] < 2:
            return {"class": None, "azimuth": None, "distance": None}
        left, right = x[:, 0], x[:, 1]
        peaks = gcc_phat_subband_peaks(left, right, sr)
        if len(peaks) >= 2:
            return [{"class": None, "azimuth": float(az), "distance": None} for az, _ in peaks]
        itd, peak, L, R, f = _gcc_phat_spectra(left, right, sr)
        az = _azimuth_from_cues(itd, peak, _ild_from_spectra(L, R, f), left, right, sr)
        return {"class": None, "azimuth": az, "distance": None}
