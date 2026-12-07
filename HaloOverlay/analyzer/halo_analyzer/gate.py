"""Is there a new sound at all? Without this, background music and ambience would produce an event on every hop."""
from collections import deque
from functools import lru_cache

import numpy as np
from scipy import signal
from scipy.signal.windows import tukey


def _stft_nperseg(sr: int) -> int:
    return max(8, 1 << int(np.round(np.log2(0.021 * sr))))


@lru_cache(maxsize=16)
def _hop_window(n: int) -> np.ndarray:
    """Tapered cosine (Tukey alpha=0.25) window: suppresses spectral leakage without inflating low-band noise variance."""
    return tukey(n, 0.25).astype(np.float32)


@lru_cache(maxsize=16)
def _band_matrix(n: int, sr: int, n_bands: int) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1.0 / sr)
    edges = np.geomspace(100.0, min(16000.0, 0.45 * sr), n_bands + 1)
    mat = np.zeros((n_bands, len(f)), dtype=np.float64)
    for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        mat[b, (f >= lo) & (f < hi)] = 1.0
    return mat


def band_db(x: np.ndarray, sr: int, n_bands: int) -> np.ndarray:
    """Mono-summed energy per log-spaced band (100 Hz..16 kHz), in dB, with Tukey windowing."""
    mono = x.mean(axis=1) if x.ndim == 2 else x
    spec = np.fft.rfft(mono * _hop_window(len(mono)))
    spectrum = spec.real ** 2 + spec.imag ** 2
    energy = _band_matrix(len(mono), sr, n_bands) @ spectrum
    return 10.0 * np.log10(energy + 1e-12)


class OnsetGate:
    """Onset when any band of the newest hop rises rise_db above that band's median over the last background_s."""

    def __init__(self, rise_db: float = 9.0, background_s: float = 3.0, hop_s: float = 0.1, n_bands: int = 24):
        self.rise_db, self.hop_s, self.n_bands = rise_db, hop_s, n_bands
        maxlen = max(1, int(round(background_s / hop_s)))
        self.history = deque(maxlen=maxlen)
        self._stft_history: deque[np.ndarray] = deque(maxlen=maxlen)
        self._bg_sr: int | None = None
        self.last_rise_db: float = 0.0

    def update_rise(self, window: np.ndarray, sr: int) -> tuple[bool, float]:
        hop = window[-int(round(self.hop_s * sr)):]
        current = band_db(hop, sr, self.n_bands)
        if self.history:
            rise = float(np.max(current - np.median(self.history, axis=0)))
            onset = rise >= self.rise_db
        else:
            rise, onset = 0.0, False
        self.last_rise_db = rise
        self.history.append(current)
        hop_mono = np.asarray(hop.mean(axis=1) if hop.ndim == 2 else hop, dtype=np.float32)
        nperseg = _stft_nperseg(sr)
        if len(hop_mono) < nperseg:
            hop_mono = np.pad(hop_mono, (0, nperseg - len(hop_mono)))
        _, _, z = signal.stft(hop_mono, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
        hop_power = (z.real ** 2 + z.imag ** 2).mean(axis=1).astype(np.float32)
        if self._bg_sr != sr:
            self._stft_history.clear()
            self._bg_sr = sr
        self._stft_history.append(hop_power)
        return onset, rise

    def update(self, window: np.ndarray, sr: int) -> bool:
        return self.update_rise(window, sr)[0]

    def background_spectrum(self) -> np.ndarray | None:
        """Rolling per-bin STFT power median over background_s, or None until >= 5 hops accumulate."""
        if len(self._stft_history) < 5:
            return None
        return np.median(self._stft_history, axis=0).astype(np.float32)


class ClassGate:
    def __init__(self, thresholds: dict[str, float] | None = None, default: float = 0.3,
                 maintain_ratio: float = 1.0):
        self.thresholds, self.default = dict(thresholds or {}), default
        self.maintain_ratio = float(np.clip(maintain_ratio, 0.1, 1.0))

    def threshold_for(self, cls: str) -> float:
        return self.thresholds.get(cls, self.default)

    def passes(self, cls: str, score: float) -> bool:
        return score >= self.threshold_for(cls)

    def passes_tracked(self, cls: str, score: float) -> bool:
        """Lower hysteresis floor for an already-tracked class so brief score dips do not split a track."""
        return score >= self.threshold_for(cls) * self.maintain_ratio
