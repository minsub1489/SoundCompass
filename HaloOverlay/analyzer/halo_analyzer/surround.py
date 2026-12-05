"""360-degree azimuth from 5.1/7.1 loopback without a model: energy vectors over the speaker layout."""
from collections import deque

import numpy as np
from scipy import signal

# Windows channel order. Azimuth: 0 front, +90 right. LFE has no direction.
LAYOUT_71 = {0: -30.0, 1: 30.0, 2: 0.0, 3: None, 4: -150.0, 5: 150.0, 6: -90.0, 7: 90.0}
LAYOUT_51 = {0: -30.0, 1: 30.0, 2: 0.0, 3: None, 4: -110.0, 5: 110.0}  # channels 4/5 are back or side pairs


def layout_for(channels: int) -> dict | None:
    return {8: LAYOUT_71, 6: LAYOUT_51}.get(channels)


def steer(window: np.ndarray, az: float, sharpness: float = 4.0) -> np.ndarray:
    """Mono mix (n, 1) of the speakers facing az, weighted cos(angle off az)^sharpness, so a classifier hears mostly
    the sound from that direction. Speakers more than 90 degrees off and the LFE are left out."""
    layout = layout_for(window.shape[1])
    gains = np.zeros(window.shape[1], np.float32)
    for ch, angle in layout.items():
        if angle is not None:
            gains[ch] = max(0.0, np.cos(np.radians(angle - az))) ** sharpness
    return (window @ gains / gains.sum())[:, None]


def _band_energy(window: np.ndarray, sr: int, channels: list[int], n_bands: int) -> np.ndarray:
    nperseg = 1 << int(np.round(np.log2(0.021 * sr)))                         # about 21 ms
    f, _, spec = signal.stft(window[:, channels].T, fs=sr, nperseg=nperseg)  # (speakers, freqs, frames)
    power = np.abs(spec) ** 2
    edges = np.geomspace(100.0, min(16000.0, 0.45 * sr), n_bands + 1)
    return np.stack([power[:, (f >= lo) & (f < hi), :].sum(axis=1) for lo, hi in zip(edges[:-1], edges[1:])],
                    axis=1)                                                  # (speakers, bands, frames)


class SurroundBackground:
    """Running per-speaker, per-band median energy floor so steady BGM/ambience does not bias 7.1 direction peaks."""

    def __init__(self, history_hops: int = 30, n_bands: int = 24):
        self.n_bands = n_bands
        self.history: deque[np.ndarray] = deque(maxlen=max(3, history_hops))
        self._shape: tuple[int, int] | None = None

    def update(self, hop: np.ndarray, sr: int) -> np.ndarray | None:
        layout = layout_for(hop.shape[1])
        if layout is None:
            return None
        channels = [c for c, a in layout.items() if a is not None]
        be = _band_energy(hop, sr, channels, self.n_bands).mean(axis=2)  # (speakers, bands)
        if self._shape != be.shape:
            self.history.clear()
            self._shape = be.shape
        floor = np.median(self.history, axis=0) if len(self.history) >= 3 else None
        self.history.append(be)
        return floor


def surround_peaks(window: np.ndarray, sr: int, n_bands: int = 24, max_peaks: int = 3,
                   background: np.ndarray | None = None) -> list[tuple[float, float]]:
    """(azimuth, share of energy) per direction peak, strongest first. [] for silence or an unknown layout.

    When `background` (speakers, bands) is given, steady background energy is subtracted per speaker/band before
    computing direction vectors so front-loaded BGM/ambience does not pull or mask transient directional sounds.
    """
    layout = layout_for(window.shape[1])
    if layout is None:
        return []
    channels = [c for c, a in layout.items() if a is not None]
    angles = np.radians([layout[c] for c in channels])
    units = np.stack([np.cos(angles), np.sin(angles)])                      # (2, speakers)

    band_energy = _band_energy(window, sr, channels, n_bands)               # (speakers, bands, frames)
    if background is not None and background.shape == band_energy.shape[:2]:
        excess = np.maximum(0.0, band_energy - background[:, :, None])
        # Fall back to raw energy if the signal equals or lies below the steady floor (e.g. continuing steady sound).
        if excess.sum() > 0.05 * band_energy.sum() and excess.sum() > 1e-10:
            band_energy = excess

    vectors = np.tensordot(units, band_energy, axes=(1, 0))                 # (2, bands, frames)
    weights = band_energy.sum(axis=0).ravel()
    total = weights.sum()
    if total <= 1e-10:
        return []
    azimuths = np.degrees(np.arctan2(vectors[1], vectors[0])).ravel()

    bins = 72
    index = np.floor(((azimuths + 180.0) % 360.0) / (360.0 / bins)).astype(int) % bins
    histogram = np.bincount(index, weights=weights, minlength=bins)
    smooth = sum(np.roll(histogram, k) for k in range(-2, 3))
    peaks = [i for i in range(bins)
             if smooth[i] >= smooth[i - 1] and smooth[i] > smooth[(i + 1) % bins]
             and histogram[[(i + k) % bins for k in range(-2, 3)]].sum() >= 0.1 * total]
    peaks.sort(key=lambda i: -smooth[i])

    out = []
    for i in peaks[:max_peaks]:
        # A single-bin source makes a flat smoothed plateau whose edge wins the peak test; re-centre on the raw bin.
        i = max(((i + k) % bins for k in range(-2, 3)), key=lambda j: histogram[j])
        centre = -180.0 + (i + 0.5) * 360.0 / bins
        near = np.abs((azimuths - centre + 180.0) % 360.0 - 180.0) <= 10.0
        w = weights[near]
        if w.sum() <= 0.0:
            continue
        mean = np.degrees(np.arctan2((w * np.sin(np.radians(azimuths[near]))).sum(),
                                     (w * np.cos(np.radians(azimuths[near]))).sum()))
        out.append((float(mean), float(w.sum() / total)))
    return out
