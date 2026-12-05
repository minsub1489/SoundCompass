import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from halo_analyzer.adapters import load_adapter

MODELEVAL = Path(__file__).resolve().parents[3] / "Saved" / "ModelEval"


def test_builtin_needs_no_modeleval(tmp_path):
    x = np.zeros((4800, 2), np.float32)
    x[:, 1] = np.sin(np.arange(4800) / 7.0)  # right channel only
    result = load_adapter("gcc_phat", tmp_path / "missing", "cpu").predict(x, 48000)
    assert result["azimuth"] > 45
    assert result["distance"] is None  # its fixed level fit is not a distance; level bins handle that


@pytest.mark.skipif(not (MODELEVAL / "adapters" / "head_efficientat_mn10_game.py").exists(), reason="needs Saved/ModelEval")
def test_head_matches_modeleval():
    """The built-in head adapter gives the scores of the Saved/ModelEval one it was copied from.
    First run downloads the 20 MB mn10 backbone into the torch hub cache."""
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    audio = np.zeros((48000, 1), np.float32)
    audio[4800:9600, 0] = rng.normal(0, 0.3, 4800)  # a 0.1 s noise burst, like a gunshot onset
    audio[:, 0] += 0.05 * np.sin(2 * np.pi * 440 * np.arange(48000) / 48000)

    builtin = load_adapter("head_efficientat_mn10_game", MODELEVAL, "cpu").predict(audio, 48000)
    # other tests put the fake `adapters` package on sys.path; it is a regular package and would beat the real one
    # (a namespace package) wherever it sits, so hide it and its modules while the real one loads
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "adapters" or k.startswith("adapters.")}
    old_path = sys.path[:]
    sys.path[:] = [str(MODELEVAL)] + [p for p in old_path if "fake_modeleval" not in p]
    try:
        original = importlib.import_module("adapters.head_efficientat_mn10_game").Adapter("cpu").predict(audio, 48000)
    finally:
        sys.path[:] = old_path
        for k in [k for k in sys.modules if k == "adapters" or k.startswith("adapters.")]:
            del sys.modules[k]
        sys.modules.update(saved)
    assert [r["class"] for r in builtin] == [r["class"] for r in original]
    for label, score in original[0]["scores"].items():
        assert builtin[0]["scores"][label] == pytest.approx(score, abs=1e-5)
