from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from halo_analyzer.adapters import load_adapter  # noqa: E402
from halo_analyzer.models.frame_stereo_seld import (  # noqa: E402
    Adapter,
    FrameStereoSELD,
    StereoSpatialExtractor,
)
from halo_analyzer.pipeline import Analyzer, AnalyzerConfig  # noqa: E402

SR = 48000
CLASSES_16 = [
    "Alarm", "Dog", "Door", "Explosion", "Fire", "Footstep", "GlassBreak", "Gunshot",
    "Hiss", "Impact", "Item", "MetalHit", "Reload", "Vehicle", "Voice", "Whoosh",
]


def test_stereo_spatial_extractor_shape_and_lr_symmetry():
    ext = StereoSpatialExtractor().eval()
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.normal(0, 0.2, (2, 2, 32000)).astype(np.float32))
    with torch.no_grad():
        f1 = ext(x)
        f2 = ext(x[:, [1, 0]])
    assert f1.shape == (2, 6, 64, 100)
    assert torch.allclose(f1[:, 0], f2[:, 0], atol=1e-5)  # Mid unchanged
    assert torch.allclose(f1[:, 1], f2[:, 1], atol=1e-5)  # Side power unchanged
    assert torch.allclose(f1[:, 2], -f2[:, 2], atol=1e-5)  # MS-IV real flips sign
    assert torch.allclose(f1[:, 3], -f2[:, 3], atol=1e-5)  # MS-IV imag flips sign
    assert torch.allclose(f1[:, 4], -f2[:, 4], atol=1e-5)  # ILD flips sign
    assert torch.allclose(f1[:, 5], f2[:, 5], atol=1e-5)  # MSC unchanged
    assert float(f1[:, 5].min()) >= 0.0 and float(f1[:, 5].max()) <= 1.0


def test_frame_stereo_seld_forward_and_missing_ckpt(tmp_path):
    with pytest.raises(FileNotFoundError):
        Adapter("cpu", ckpt_path=tmp_path / "missing.pt")

    model = FrameStereoSELD(CLASSES_16, use_pretrained_eat=False).eval()
    x = torch.randn(2, 2, 32000)
    with torch.no_grad():
        sed, sad, acc = model(x)
    assert sed.shape == (2, 20, 16)
    assert sad.shape == (2, 20, 1)
    assert acc.shape == (2, 20, 16, 3)
    assert bool((acc[..., 0] >= 0.0).all()) and bool((acc[..., 0] <= 1.0).all())
    assert bool((acc[..., 1] >= -1.0).all()) and bool((acc[..., 1] <= 1.0).all())
    assert bool((acc[..., 2] >= 1.0).all()) and bool((acc[..., 2] <= 40.0).all())


def test_joint_single_pass_pipeline_and_recommended_thresholds(tmp_path):
    model = FrameStereoSELD(CLASSES_16, use_pretrained_eat=False).eval()
    ckpt = tmp_path / "dummy_frame_seld.pt"
    rec_ths = {c: 0.05 for c in CLASSES_16}
    torch.save({
        "state": model.state_dict(),
        "classes": CLASSES_16,
        "sad_threshold": 0.0,
        "class_thresholds": rec_ths,
    }, ckpt)

    ad = Adapter("cpu", ckpt_path=ckpt, use_cuda_graph=False)
    calls = {"n": 0}
    orig_predict = ad.predict

    def counted_predict(audio, sr):
        calls["n"] += 1
        return orig_predict(audio, sr)

    ad.predict = counted_predict
    cfg = AnalyzerConfig(class_map={"Whoosh": "Throwable", "MetalHit": "Throwable", "Hiss": "Throwable"})
    an = Analyzer(ad, ad, "frame_stereo_seld", cfg)
    assert an.classes.thresholds.get("Door") == pytest.approx(0.05)

    rng = np.random.default_rng(7)
    burst = np.zeros((SR, 2), dtype=np.float32)
    burst[-int(0.2 * SR):] = rng.normal(0, 0.3, (int(0.2 * SR), 2)).astype(np.float32)
    for k in range(3):
        an.process(np.zeros((SR, 2), dtype=np.float32), SR, k * 0.1)
    calls["n"] = 0
    mode, events = an.process(burst, SR, 0.3)
    assert mode == "stereo"
    # Joint spatial is classifier runs predict() exactly ONCE on the hop
    assert calls["n"] == 1
    assert len(events) >= 1 and events[0].dist_m is not None


def test_frame_stereo_seld_trained_weights_and_cuda_graph():
    from halo_analyzer.models.frame_stereo_seld import BUNDLED_CKPT, FALLBACK_CKPT

    if not (BUNDLED_CKPT.is_file() or FALLBACK_CKPT.is_file()):
        pytest.skip("frame_stereo_seld.pt not trained yet")

    ad_cpu = load_adapter("frame_stereo_seld", Path(__file__).resolve().parents[3] / "HaloOverlay" / "training", "cpu")
    rng = np.random.default_rng(11)
    stereo = rng.normal(0, 0.2, (SR, 2)).astype(np.float32)
    out = ad_cpu.predict(stereo, SR)
    assert 1 <= len(out) <= 3 and len(out[0]["scores"]) == 16
    # Near-silence Zero-Target suppression check
    silent = rng.normal(0, 1e-4, (SR, 2)).astype(np.float32)
    out_zt = ad_cpu.predict(silent, SR)
    assert out_zt[0]["sad"] < ad_cpu.sad_threshold

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    ad_eager = Adapter("cuda", use_cuda_graph=False)
    ad_graph = Adapter("cuda", use_cuda_graph=True)
    assert set(ad_graph._graphs) == {1, 2, 3, 4}
    r_e = ad_eager.predict(stereo, SR)
    r_g = ad_graph.predict(stereo, SR)
    for c in ad_eager.classes:
        assert r_g[0]["scores"][c] == pytest.approx(r_e[0]["scores"][c], abs=2e-2)


def test_single_gate_no_double_sad_multiplication(tmp_path):
    model = FrameStereoSELD(CLASSES_16, use_pretrained_eat=False).eval()
    ckpt = tmp_path / "dummy_gate.pt"
    torch.save({
        "state": model.state_dict(),
        "classes": CLASSES_16,
        "sad_threshold": 0.40,
        "class_thresholds": {c: 0.4 for c in CLASSES_16},
    }, ckpt)

    ad = Adapter("cpu", ckpt_path=ckpt, use_cuda_graph=False, sad_threshold=0.25)
    assert ad.sad_threshold == pytest.approx(0.25)

    sed_lg = np.full((20, 16), -5.0, dtype=np.float32)
    sed_lg[3, 7] = 2.0  # Gunshot logit = 2.0 -> sigmoid = 0.880797
    sad_lg = np.full((20, 1), -2.0, dtype=np.float32)
    sad_lg[3, 0] = 0.0  # max_sad = 0.50 >= 0.25
    acc = np.zeros((20, 16, 3), dtype=np.float32)
    acc[..., 0] = 1.0
    acc[..., 2] = 8.0

    out = ad._decode_one(sed_lg, sad_lg, acc, rms=0.1)
    expected = float(1.0 / (1.0 + np.exp(-2.0)))
    assert out[0]["scores"]["Gunshot"] == pytest.approx(expected, abs=1e-5)


def test_head_hybrid_seld_load_batch_silence_and_single_pass_pipeline():
    from halo_analyzer.models.frame_stereo_seld import BUNDLED_CKPT, FALLBACK_CKPT

    if not (BUNDLED_CKPT.is_file() or FALLBACK_CKPT.is_file()):
        pytest.skip("frame_stereo_seld.pt not trained yet")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    me = Path(__file__).resolve().parents[3] / "HaloOverlay" / "training"
    ad = load_adapter("head_hybrid_seld", me, dev)
    assert hasattr(ad, "recommended_thresholds") and len(ad.recommended_thresholds) == 16

    rng = np.random.default_rng(23)
    # Strong 1 kHz panned tone + transient so SAD clearly activates on item 0, digital silence on item 1
    t = np.arange(SR, dtype=np.float32) / SR
    tone = 0.25 * np.sin(2.0 * np.pi * 1000.0 * t)
    active = np.stack([0.2 * tone, 0.9 * tone], axis=1).astype(np.float32)
    silent = rng.normal(0, 1e-4, (SR, 2)).astype(np.float32)

    ens_batch_sizes = []
    orig_ens_batch = ad.ens.predict_probs_batch

    def wrapped_ens(audios, sr):
        ens_batch_sizes.append(len(audios))
        return orig_ens_batch(audios, sr)

    ad.ens.predict_probs_batch = wrapped_ens
    res_pair = ad.predict_batch([active, silent], SR)
    assert len(res_pair) == 2
    # Item 0 active (> sad_threshold) invokes ensemble once (batch size <= 1), silence is skipped
    assert all(bs <= 1 for bs in ens_batch_sizes)
    assert res_pair[1][0]["sad"] < ad.sad_threshold
    assert res_pair[0][0]["azimuth"] is not None and res_pair[0][0]["distance"] is not None

    # Joint single-pass Analyzer integration
    ad.ens.predict_probs_batch = orig_ens_batch
    pred_calls = {"n": 0}
    orig_pred = ad.predict

    def counted_pred(audio, sr):
        pred_calls["n"] += 1
        return orig_pred(audio, sr)

    ad.predict = counted_pred
    cfg = AnalyzerConfig(class_map={"Whoosh": "Throwable", "MetalHit": "Throwable", "Hiss": "Throwable"})
    an = Analyzer(ad, ad, "head_hybrid_seld", cfg)
    for k in range(3):
        an.process(np.zeros((SR, 2), dtype=np.float32), SR, k * 0.1)
    pred_calls["n"] = 0
    mode, events = an.process(active, SR, 0.3)
    assert mode == "stereo" and pred_calls["n"] == 1
    assert len(events) >= 1 and events[0].dist_m is not None
