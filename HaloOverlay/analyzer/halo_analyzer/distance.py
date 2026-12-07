"""Distance bin from loudness: games reuse the same assets, so once the class is known, quieter means farther.

The reference is relative to this session's own loud examples of the class, so system and game volume cancel out.
shortcut: bins assume ~6 dB per doubling of distance; recalibrate near_db/mid_db per game when calibration exists.
"""
from collections import defaultdict, deque

import numpy as np


def power_db(window: np.ndarray) -> float:
    """Mean power over time, summed over channels (the analyzer's one level convention); dBFS."""
    x = window if window.ndim == 2 else window[:, None]
    return float(10.0 * np.log10(np.mean(np.sum(x ** 2, axis=1)) + 1e-12))


def peak_db(window: np.ndarray, sr: int, frame_s: float = 0.05) -> float:
    """Loudest 50 ms frame, dBFS summed over channels; -120 for silence."""
    x = window if window.ndim == 2 else window[:, None]
    frame = max(1, int(round(frame_s * sr)))
    n = len(x) // frame * frame
    if n == 0:
        return -120.0
    ms = (x[:n] ** 2).sum(axis=1).reshape(-1, frame).mean(axis=1)
    return float(max(-120.0, 10.0 * np.log10(ms.max() + 1e-12)))


def muffled_score(window: np.ndarray, sr: int, cutoff_hz: float = 1500.0) -> float:
    """Estimate high-frequency attenuation (0 clear .. 1 muffled) around UE/WebTestbed's 1,500 Hz occlusion LPF."""
    mono = window.mean(axis=1) if window.ndim == 2 else np.asarray(window, dtype=np.float32)
    if len(mono) == 0:
        return 0.0
    spec = np.abs(np.fft.rfft(mono.astype(np.float64))) ** 2
    f = np.fft.rfftfreq(len(mono), 1.0 / sr)
    low = float(spec[(f >= 150.0) & (f < cutoff_hz)].sum())
    high = float(spec[(f >= cutoff_hz * 1.33) & (f <= min(8000.0, 0.45 * sr))].sum())
    if low + high <= 1e-12:
        return 0.0
    # Unoccluded broadband/pink SFX sit above -4 dB (2-8 kHz vs 150-1.5 kHz);
    # 1.5 kHz LPF occlusion drops that ratio to -12..-22 dB.
    ratio_db = 10.0 * np.log10((high + 1e-15) / (low + 1e-15))
    return float(np.clip((-4.0 - ratio_db) / 12.0, 0.0, 1.0))


class LevelDistance:
    """Bins relative to the session's own prior observations; estimate before observe so the current sample is out."""

    def __init__(self, defaults: dict[str, float] | None = None, near_db: float = 6.0, mid_db: float = 18.0,
                 window_s: float = 180.0, min_obs: int = 3, percentile: float = 95.0):
        self.defaults = dict(defaults or {})
        self.near_db, self.mid_db, self.window_s, self.min_obs, self.percentile = near_db, mid_db, window_s, min_obs, percentile
        self.seen: dict[str, deque] = defaultdict(deque)

    def observe(self, cls: str, level_db: float, t: float) -> None:
        self.seen[cls].append((t, level_db))

    def estimate(self, cls: str, level_db: float, t: float) -> str | None:
        """Bin for a sample from the observations so far; call observe() afterwards, not before."""
        seen = self.seen[cls]
        while seen and t - seen[0][0] > self.window_s:
            seen.popleft()
        if len(seen) >= self.min_obs:
            reference = float(np.percentile([db for _, db in seen], self.percentile))
        elif cls in self.defaults:
            reference = self.defaults[cls]
        else:
            return None
        below = reference - level_db
        return "near" if below <= self.near_db else ("mid" if below <= self.mid_db else "far")
