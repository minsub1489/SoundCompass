from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from halo_analyzer.adapters import load_adapter  # noqa: E402
from halo_analyzer.models.neural_separator import NeuralSeparator, SuDoRMRF3Stem  # noqa: E402
from halo_analyzer.pipeline import Analyzer, AnalyzerConfig  # noqa: E402

SR = 48000


def test_sudormrf_shape_and_mixture_consistency():
    model = SuDoRMRF3Stem().eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert 1_000_000 <= n_params <= 3_000_000

    rng = np.random.default_rng(0)
    stereo = torch.from_numpy(rng.normal(0, 0.2, (2, 2, 32000)).astype(np.float32))
    with torch.no_grad():
        stems = model(stereo)
    assert stems.shape == (2, 3, 32000)
    x_mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
    assert torch.allclose(stems.sum(dim=1), x_mono, atol=1e-4)

    # Arbitrary odd length padding check
    odd = torch.from_numpy(rng.normal(0, 0.1, (1, 2, 17777)).astype(np.float32))
    with torch.no_grad():
        out_odd = model(odd)
    assert out_odd.shape == (1, 3, 17777)


def test_neural_separator_active_stem_filtering_and_missing_ckpt(tmp_path):
    with pytest.raises(FileNotFoundError):
        NeuralSeparator("cpu", ckpt_path=tmp_path / "missing.pt")

    model = SuDoRMRF3Stem().eval()
    ckpt = tmp_path / "dummy_sep.pt"
    torch.save({
        "state": model.state_dict(),
        "config": {"enc_dim": 256, "bottleneck_dim": 128, "mid_dim": 256, "n_blocks": 8, "upsampling_depth": 4, "n_stems": 3},
    }, ckpt)

    sep = NeuralSeparator("cpu", ckpt_path=ckpt, use_cuda_graph=False, min_rel_db=-22.0)
    rng = np.random.default_rng(1)
    stereo = rng.normal(0, 0.2, (SR, 2)).astype(np.float32)
    mono = rng.normal(0, 0.2, SR).astype(np.float32)
    for audio in (stereo, mono):
        stems = sep.separate(audio, SR)
        assert 1 <= len(stems) <= 3
        for s in stems:
            assert s.shape == (SR, 1) and s.dtype == np.float32

    # Extreme negative threshold returns all 3 stems, strict threshold filters quietest
    all_three = sep.separate(stereo, SR, min_rel_db=-200.0)
    assert len(all_three) == 3


def test_neural_separator_bundled_weights_and_cuda_graph():
    from halo_analyzer.models.neural_separator import BUNDLED_CKPT

    if not BUNDLED_CKPT.is_file():
        pytest.skip("neural_sep_3stem.pt not trained/bundled yet")

    sep_cpu = NeuralSeparator("cpu", use_cuda_graph=False)
    rng = np.random.default_rng(2)
    clip = rng.normal(0, 0.15, (SR, 2)).astype(np.float32)
    stems_cpu = sep_cpu.separate(clip, SR)
    assert 1 <= len(stems_cpu) <= 3

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    sep_eager = NeuralSeparator("cuda", use_cuda_graph=False)
    sep_graph = NeuralSeparator("cuda", use_cuda_graph=True)
    assert sep_graph._graph is not None
    raw_e, _ = sep_eager.separate_raw(clip, SR)
    raw_g, _ = sep_graph.separate_raw(clip, SR)
    assert np.allclose(raw_e, raw_g, atol=2e-2)


def test_pipeline_neural_separation_integration(tmp_path):
    fake = Path(__file__).parent / "fake_modeleval"
    clf = load_adapter("fake_classifier", fake, "cpu")
    spa = load_adapter("fake_spatial", fake, "cpu")

    class _MockSep:
        def __init__(self):
            self.calls = 0

        def separate(self, audio, sr):
            self.calls += 1
            m = audio.mean(axis=1, keepdims=True) if audio.ndim == 2 else audio[:, None]
            return [m * 0.8, m * 0.4]

    sep = _MockSep()
    cfg = AnalyzerConfig(neural_separation=True, neural_sep_alpha=0.85)
    an = Analyzer(clf, spa, "fake_spatial", cfg, separator=sep)

    rng = np.random.default_rng(5)
    burst = np.zeros((SR, 2), dtype=np.float32)
    burst[-int(0.2 * SR):] = rng.normal(0, 0.3, (int(0.2 * SR), 2)).astype(np.float32)
    for k in range(3):
        an.process(np.zeros((SR, 2), dtype=np.float32), SR, k * 0.1)
    mode, events = an.process(burst, SR, 0.3)
    assert mode == "stereo"
    assert sep.calls >= 1
    assert len(events) >= 1
