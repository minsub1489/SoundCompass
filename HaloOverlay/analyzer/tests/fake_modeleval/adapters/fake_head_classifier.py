"""Test double shaped like the trained heads: a list with one dict per picked class, each carrying all scores."""


class Adapter:
    def __init__(self, device="cpu"):
        self.calls = 0

    def predict(self, audio, sr):
        self.calls += 1
        scores = {"Door": 0.9, "Voice": 0.7, "Gunshot": 0.1}
        return [{"class": c, "scores": scores, "azimuth": None, "distance": None} for c in ("Door", "Voice")]
