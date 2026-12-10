import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from halo_analyzer.adapters import load_adapter

MODELEVAL = Path(__file__).resolve().parents[3] / "HaloOverlay" / "training"


def test_builtin_needs_no_modeleval(tmp_path):
    x = np.zeros((4800, 2), np.float32)
    x[:, 1] = np.sin(np.arange(4800) / 7.0)  # right channel only
    result = load_adapter("gcc_phat", tmp_path / "missing", "cpu").predict(x, 48000)
    assert result["azimuth"] > 45
    assert result["distance"] is None  # its fixed level fit is not a distance; level bins handle that


@pytest.mark.skipif(not (MODELEVAL / "adapters" / "head_efficientat_mn10_game.py").exists(), reason="needs HaloOverlay/training")
def test_head_matches_modeleval():
    """The built-in head adapter gives the scores of the HaloOverlay/training one it was copied from.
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


def test_gcc_phat_returns_none_distance_and_sr_scaled_pan():
    from halo_analyzer.models.gcc_phat import Adapter

    ad = Adapter("cpu")
    for sr in (44100, 96000):
        n = int(0.2 * sr)
        sig = np.random.default_rng(1).standard_normal(n).astype(np.float32)
        x = np.stack([sig * 0.1, sig * 0.9], axis=1)
        res = ad.predict(x, sr)
        assert isinstance(res, dict)
        assert res["distance"] is None
        assert res["azimuth"] > 45.0


def test_gcc_phat_subband_multisource():
    from halo_analyzer.models.gcc_phat import Adapter

    sr = 48000
    n = int(0.2 * sr)
    t = np.arange(n) / sr
    rng = np.random.default_rng(5)
    # Low-frequency left source + high-frequency right source
    low = np.sin(2 * np.pi * 450.0 * t).astype(np.float32) * 0.5 + rng.normal(0, 0.01, n).astype(np.float32)
    high = np.sin(2 * np.pi * 3200.0 * t).astype(np.float32) * 0.5
    x = np.zeros((n, 2), np.float32)
    x[:, 0] = low * 0.9 + high * 0.05
    x[:, 1] = low * 0.05 + high * 0.9
    res = Adapter("cpu").predict(x, sr)
    assert isinstance(res, list) and len(res) >= 2
    azs = sorted(r["azimuth"] for r in res)
    assert azs[0] < -20.0 and azs[-1] > 20.0


@pytest.mark.skipif(not (MODELEVAL / "adapters" / "head_efficientat_mn10_game.py").exists(), reason="needs HaloOverlay/training")
def test_efficientat_predict_batch_and_1d():
    pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    a = rng.normal(0, 0.2, 48000).astype(np.float32)
    b = np.stack([rng.normal(0, 0.2, 48000).astype(np.float32)] * 2, axis=1)
    ad = load_adapter("head_efficientat_mn10_game", MODELEVAL, "cpu")
    single = [ad.predict(a, 48000), ad.predict(b, 48000)]
    batched = ad.predict_batch([a, b], 48000)
    assert len(batched) == 2
    for s, m in zip(single, batched):
        assert [r["class"] for r in s] == [r["class"] for r in m]
        for label, score in s[0]["scores"].items():
            assert m[0]["scores"][label] == pytest.approx(score, abs=1e-5)


def test_efficientat_cuda_graph_parity():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from halo_analyzer.models.head_efficientat_mn10_game import Adapter

    rng = np.random.default_rng(3)
    clips = [rng.normal(0, 0.2, (48000, 1)).astype(np.float32) for _ in range(3)]
    eager = Adapter("cuda", use_cuda_graph=False)
    graphed = Adapter("cuda", use_cuda_graph=True)
    assert set(graphed._cuda_graphs) == {1, 2, 3, 4}
    s_eager = eager.predict(clips[0], 48000)
    s_graph = graphed.predict(clips[0], 48000)
    b_eager = eager.predict_batch(clips, 48000)
    b_graph = graphed.predict_batch(clips, 48000)
    assert s_graph[0]["class"] == s_eager[0]["class"]
    for label, val in s_eager[0]["scores"].items():
        assert s_graph[0]["scores"][label] == pytest.approx(val, abs=1e-2)
    for ea, gr in zip(b_eager, b_graph):
        assert gr[0]["class"] == ea[0]["class"]
        for label, val in ea[0]["scores"].items():
            assert gr[0]["scores"][label] == pytest.approx(val, abs=1e-2)


def test_short_efficientat_predict_batch_and_1d(tmp_path):
    pytest.importorskip("torch")
    rng = np.random.default_rng(12)
    a = rng.normal(0, 0.2, 48000).astype(np.float32)
    b = np.stack([rng.normal(0, 0.2, 48000).astype(np.float32)] * 2, axis=1)
    ad = load_adapter("head_efficientat_mn10_short", tmp_path / "missing", "cpu")
    assert ad.pad_seconds == pytest.approx(1.0)
    assert ad._target_samples == 32000
    single = [ad.predict(a, 48000), ad.predict(b, 48000)]
    batched = ad.predict_batch([a, b], 48000)
    assert len(batched) == 2
    for s, m in zip(single, batched):
        assert [r["class"] for r in s] == [r["class"] for r in m]
        for label, score in s[0]["scores"].items():
            assert m[0]["scores"][label] == pytest.approx(score, abs=1e-5)


def test_short_efficientat_cuda_graph_parity():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from halo_analyzer.models.head_efficientat_mn10_short import Adapter

    rng = np.random.default_rng(13)
    clips = [rng.normal(0, 0.2, (48000, 1)).astype(np.float32) for _ in range(3)]
    eager = Adapter("cuda", use_cuda_graph=False)
    graphed = Adapter("cuda", use_cuda_graph=True)
    assert set(graphed._cuda_graphs) == {1, 2, 3, 4}
    assert graphed._graph_mel_shape is not None and graphed._graph_mel_shape[1] < 150
    s_eager = eager.predict(clips[0], 48000)
    s_graph = graphed.predict(clips[0], 48000)
    b_eager = eager.predict_batch(clips, 48000)
    b_graph = graphed.predict_batch(clips, 48000)
    assert s_graph[0]["class"] == s_eager[0]["class"]
    for label, val in s_eager[0]["scores"].items():
        assert s_graph[0]["scores"][label] == pytest.approx(val, abs=1e-2)
    for ea, gr in zip(b_eager, b_graph):
        assert gr[0]["class"] == ea[0]["class"]
        for label, val in ea[0]["scores"].items():
            assert gr[0]["scores"][label] == pytest.approx(val, abs=1e-2)


def test_dcase2025_seld_game_adapter_and_missing_ckpt(tmp_path):
    pytest.importorskip("torch")
    from halo_analyzer.models.dcase2025_seld_game import Adapter

    with pytest.raises(FileNotFoundError):
        Adapter("cpu", ckpt_path=tmp_path / "missing.pt")

    ad = load_adapter("dcase2025_seld_game", tmp_path / "missing", "cpu")
    rng = np.random.default_rng(14)
    stereo = rng.normal(0, 0.2, (48000, 2)).astype(np.float32)
    short_mono = rng.normal(0, 0.2, 12000).astype(np.float32)
    for audio in (stereo, short_mono):
        res = ad.predict(audio, 48000)
        assert isinstance(res, list) and 1 <= len(res) <= 3
        for item in res:
            assert item["class"] in ad.classes
            assert isinstance(item["scores"], dict) and len(item["scores"]) == len(ad.classes)
            assert -180.0 <= item["azimuth"] <= 180.0
            assert item["distance"] >= 0.0


def test_head_gpu_ensemble_fallback_and_batch(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from halo_analyzer.models.head_gpu_ensemble import Adapter

    local_hub = Path(__file__).resolve().parents[3] / "HaloOverlay" / "training" / "hf-cache" / "hub"
    if not (local_hub / "models--laion--larger_clap_general").exists():
        pytest.skip("needs local CLAP cache")

    rng = np.random.default_rng(21)
    a = rng.normal(0, 0.2, 48000).astype(np.float32)
    b = np.stack([rng.normal(0, 0.2, 48000).astype(np.float32)] * 2, axis=1)
    ad = Adapter("cpu", ft_dir=tmp_path / "no_ft")
    assert ad.is_finetuned is False
    single = [ad.predict(a, 48000), ad.predict(b, 48000)]
    batched = ad.predict_batch([a, b], 48000)
    assert len(batched) == 2
    for s, m in zip(single, batched):
        assert [r["class"] for r in s] == [r["class"] for r in m]
        assert len(s[0]["scores"]) == 16
        for label, score in s[0]["scores"].items():
            assert 0.0 <= score <= 1.0
            assert m[0]["scores"][label] == pytest.approx(score, abs=1e-5)


def test_head_gpu_ensemble_cuda_graph_parity():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    ft_dir = Path(__file__).resolve().parents[3] / "HaloOverlay" / "training" / "weights"
    if not ((ft_dir / "efficientat_mn10_ft.pt").is_file() and (ft_dir / "clap_general_ft.pt").is_file()):
        pytest.skip("needs fine-tuned weights in HaloOverlay/training/weights")
    from halo_analyzer.models.head_gpu_ensemble import Adapter

    rng = np.random.default_rng(22)
    clips = [rng.normal(0, 0.2, (48000, 1)).astype(np.float32) for _ in range(3)]
    eager = Adapter("cuda", use_cuda_graph=False)
    graphed = Adapter("cuda", use_cuda_graph=True)
    assert graphed.is_finetuned is True
    assert set(graphed._eat_graphs) == {1, 2, 3, 4}
    assert set(graphed._clap_graphs) == {1, 2, 3, 4}
    s_eager = eager.predict(clips[0], 48000)
    s_graph = graphed.predict(clips[0], 48000)
    b_eager = eager.predict_batch(clips, 48000)
    b_graph = graphed.predict_batch(clips, 48000)
    for label, val in s_eager[0]["scores"].items():
        assert s_graph[0]["scores"][label] == pytest.approx(val, abs=2e-2)
    for ea, gr in zip(b_eager, b_graph):
        for label, val in ea[0]["scores"].items():
            assert gr[0]["scores"][label] == pytest.approx(val, abs=2e-2)


def test_clap_game_predict_batch(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    local_hub = Path(__file__).resolve().parents[3] / "HaloOverlay" / "training" / "hf-cache" / "hub"
    if not (local_hub / "models--laion--larger_clap_general").exists():
        pytest.skip("needs local CLAP cache")

    ad = load_adapter("head_clap_general_game", tmp_path / "missing", "cpu")
    rng = np.random.default_rng(23)
    a = rng.normal(0, 0.2, 48000).astype(np.float32)
    b = rng.normal(0, 0.2, (48000, 2)).astype(np.float32)
    single = [ad.predict(a, 48000), ad.predict(b, 48000)]
    batched = ad.predict_batch([a, b], 48000)
    assert len(batched) == 2
    for s, m in zip(single, batched):
        assert s[0]["class"] == m[0]["class"]
        for label, val in s[0]["scores"].items():
            assert m[0]["scores"][label] == pytest.approx(val, abs=1e-5)
