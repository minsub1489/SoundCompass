"""Real-time (~1-2 ms) overlapping-sound separation: Spatial TF-Masking + Background Wiener Subtraction."""
import numpy as np
from scipy import signal

from .surround import layout_for, steer

HEAD_RADIUS = 0.0875  # m, Woodworth spherical head model
SPEED_OF_SOUND = 343.0


def stft_nperseg(sr: int) -> int:
    """21 ms power-of-two STFT window matching surround.py."""
    return max(8, 1 << int(np.round(np.log2(0.021 * sr))))


def _istft_exact(zxx: np.ndarray, sr: int, nperseg: int, n_samples: int) -> np.ndarray:
    _, y = signal.istft(zxx, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    y = np.asarray(y, dtype=np.float32)
    if len(y) < n_samples:
        y = np.pad(y, (0, n_samples - len(y)))
    return y[:n_samples]


def _istft_batch(zxx: np.ndarray, sr: int, nperseg: int, n_samples: int) -> list[np.ndarray]:
    _, ys = signal.istft(zxx, fs=sr, nperseg=nperseg, noverlap=nperseg // 2, freq_axis=-2, time_axis=-1)
    ys = np.asarray(ys, dtype=np.float32)
    if ys.shape[-1] < n_samples:
        ys = np.pad(ys, ((0, 0), (0, n_samples - ys.shape[-1])))
    return [ys[k, :n_samples, None] for k in range(ys.shape[0])]


def _woodworth_tau(az_deg: float) -> float:
    """Interaural time delay (s) by which right channel leads left (+ = source on right)."""
    theta = np.radians(float(np.clip(az_deg, -90.0, 90.0)))
    return float(HEAD_RADIUS / SPEED_OF_SOUND * (theta + np.sin(theta)))


def separate_stereo_tf(
    audio: np.ndarray,
    sr: int,
    azimuths: list[float],
    sharpness: float = 2.0,
    floor: float = 0.12,
) -> list[np.ndarray]:
    """Separate overlapping stereo sources via joint ILD/pan + IPD phase time-frequency soft masking.

    Returns one (N, 1) float32 waveform per requested azimuth in [-90, 90].
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    n_samples = arr.shape[0]
    if not azimuths:
        return []
    if arr.shape[1] < 2 or len(azimuths) == 1:
        mono = arr[:, 0:1] if arr.shape[1] == 1 else arr.mean(axis=1, keepdims=True)
        return [mono.astype(np.float32, copy=False) for _ in azimuths]

    nperseg = min(stft_nperseg(sr), max(8, n_samples))
    f, _, z_lr = signal.stft(arr[:, :2].T, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    z_l, z_r = z_lr[0], z_lr[1]  # (F, T)

    # Constant-power pan unit vector (cos >= 0 on [-90, 90] deg)
    pan_sin = np.clip((4.0 / np.pi) * np.arctan2(np.abs(z_r), np.abs(z_l) + 1e-12) - 1.0, -1.0, 1.0).astype(np.float32)
    pan_cos = np.sqrt(np.maximum(0.0, 1.0 - pan_sin * pan_sin))

    # Observed IPD: Z_R * conj(Z_L) has phase +2*pi*f*tau when R leads L (source on right)
    cross = z_r * np.conj(z_l)
    f_band = (f >= 200.0) & (f <= 2500.0)
    use_ipd = False
    if np.any(f_band):
        cb = cross[f_band]
        mag = np.abs(cb)
        ipd_band = np.angle(cb)
        mean_abs_ipd = float(np.sum(np.abs(ipd_band) * mag) / (np.sum(mag) + 1e-12))
        use_ipd = mean_abs_ipd > 0.08
        f_ipd = (2.0 * np.pi * f[f_band, None]).astype(np.float32)

    affinities = []
    steered_specs = []
    for az in azimuths:
        az_c = float(np.clip(az, -90.0, 90.0))
        rad = np.radians(az_c)
        cos_d = np.maximum(0.0, pan_cos * float(np.cos(rad)) + pan_sin * float(np.sin(rad)))
        ild_sim = cos_d ** sharpness
        if use_ipd:
            tau = _woodworth_tau(az_c)
            ipd_sim = 0.5 * (1.0 + np.cos(ipd_band - f_ipd * tau))
            aff = ild_sim.copy()
            aff[f_band] *= 0.55 + 0.45 * ipd_sim
        else:
            aff = ild_sim
        affinities.append(aff)

        theta = np.radians(az_c + 90.0) * 0.5
        steered_specs.append(float(np.cos(theta)) * z_l + float(np.sin(theta)) * z_r)

    weights = np.stack(affinities, axis=0) + 1e-6
    weights /= weights.sum(axis=0, keepdims=True)
    masks = floor + (1.0 - floor) * weights
    return _istft_batch(np.stack(steered_specs, axis=0) * masks, sr, nperseg, n_samples)


def separate_surround_tf(
    audio: np.ndarray,
    sr: int,
    azimuths: list[float],
    sharpness: float = 3.0,
    floor: float = 0.10,
) -> list[np.ndarray]:
    """Separate overlapping 5.1/7.1 surround sources via speaker-energy-vector TF masking.

    Returns one (N, 1) float32 waveform per azimuth in [-180, 180].
    """
    arr = np.asarray(audio, dtype=np.float32)
    n_samples = arr.shape[0]
    if not azimuths:
        return []
    layout = layout_for(arr.shape[1]) if arr.ndim == 2 else None
    if layout is None:
        return [arr.mean(axis=1, keepdims=True) if arr.ndim == 2 else arr[:, None] for _ in azimuths]
    if len(azimuths) == 1:
        return [steer(arr, azimuths[0])]

    channels = [c for c, a in layout.items() if a is not None]
    spk_angles = np.radians([layout[c] for c in channels])
    cos_s = np.cos(spk_angles).astype(np.float32)
    sin_s = np.sin(spk_angles).astype(np.float32)

    nperseg = min(stft_nperseg(sr), max(8, n_samples))
    _, _, z_ch = signal.stft(arr[:, channels].T, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)  # (S, F, T)
    power = (z_ch.real ** 2 + z_ch.imag ** 2).astype(np.float32)
    vx = np.tensordot(cos_s, power, axes=(0, 0))
    vy = np.tensordot(sin_s, power, axes=(0, 0))
    vnorm = np.sqrt(vx * vx + vy * vy) + 1e-12
    ux, uy = vx / vnorm, vy / vnorm

    affinities = []
    steered_specs = []
    for az in azimuths:
        rad = np.radians(az)
        cos_d = ux * float(np.cos(rad)) + uy * float(np.sin(rad))
        aff = (0.5 * (1.0 + cos_d)) ** sharpness
        affinities.append(aff)

        gains = np.maximum(0.0, np.cos(spk_angles - rad)).astype(np.float32) ** 4.0
        g_sum = float(gains.sum())
        if g_sum > 0.0:
            gains /= g_sum
        steered_specs.append(np.tensordot(gains, z_ch, axes=(0, 0)))

    weights = np.stack(affinities, axis=0) + 1e-6
    weights /= weights.sum(axis=0, keepdims=True)
    masks = floor + (1.0 - floor) * weights
    return _istft_batch(np.stack(steered_specs, axis=0) * masks, sr, nperseg, n_samples)


def extract_foreground_wiener(
    audio: np.ndarray,
    sr: int,
    bg_spectrum: np.ndarray | None = None,
    floor: float = 0.15,
    oversub: float = 1.0,
) -> np.ndarray:
    """Suppress stationary background ambience/music via soft Wiener spectral gain."""
    arr = np.asarray(audio, dtype=np.float32)
    was_2d = arr.ndim == 2
    mono = arr.mean(axis=1) if was_2d else arr
    n_samples = len(mono)
    if n_samples == 0:
        return arr.copy()

    nperseg = min(stft_nperseg(sr), max(8, n_samples))
    _, _, z = signal.stft(mono, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    power = (z.real ** 2 + z.imag ** 2).astype(np.float32)

    if bg_spectrum is not None:
        bg = np.asarray(bg_spectrum, dtype=np.float32).ravel()
        if len(bg) != power.shape[0]:
            bg = np.interp(
                np.linspace(0.0, 1.0, power.shape[0]),
                np.linspace(0.0, 1.0, len(bg)),
                bg,
            ).astype(np.float32)
        bg_col = bg[:, None]
    else:
        bg_col = np.percentile(power, 20.0, axis=1, keepdims=True).astype(np.float32)
        # Skip subtraction on clean transients whose stationary floor is negligible
        if float(bg_col.mean()) < 1e-4 * float(power.mean() + 1e-12):
            return mono[:, None] if was_2d else mono.copy()

    gain = np.clip((power - oversub * bg_col) / (power + 1e-12), floor, 1.0).astype(np.float32)
    fg = _istft_exact(z * gain, sr, nperseg, n_samples)
    return fg[:, None] if was_2d else fg
