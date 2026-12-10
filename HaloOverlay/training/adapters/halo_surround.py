"""The halo analyzer's model-free 7.1 azimuth (HaloOverlay/analyzer/halo_analyzer/surround.py). No class, no distance."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "HaloOverlay" / "analyzer"))
from halo_analyzer.surround import surround_peaks  # noqa: E402


class Adapter:
    name = "halo surround energy vectors"

    def __init__(self, device="cpu"):
        pass  # numpy only

    def predict(self, audio, sr):
        peaks = surround_peaks(audio, sr)
        return [{"class": None, "azimuth": az, "distance": None} for az, _ in peaks] or {"class": None, "azimuth": None, "distance": None}
