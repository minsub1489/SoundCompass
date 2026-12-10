from pathlib import Path
from unittest import mock

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from halo_analyzer.__main__ import load_config  # noqa: E402
from halo_analyzer.models.frame_stereo_seld import Adapter as StereoV1Adapter, FrameStereoSELD  # noqa: E402
from halo_analyzer.models.frame_stereo_seld_v2 import Adapter as StereoV2Adapter, FrameStereoSELDV2  # noqa: E402
from halo_analyzer.models.frame_surround71_seld import Adapter as Surround71Adapter, FrameSurround71SELD  # noqa: E402
from halo_analyzer.models.spatial_tse import Adapter as SpatialTSEAdapter, SpatialTSE  # noqa: E402
from halo_analyzer.pipeline import Analyzer, AnalyzerConfig  # noqa: E402

SR = 48000
CLASSES_16 = [
    "Alarm", "Dog", "Door", "Explosion", "Fire", "Footstep", "GlassBreak", "Gunshot",
    "Hiss", "Impact", "Item", "MetalHit", "Reload", "Vehicle", "Voice", "Whoosh",
]


def test_causal_frames_decoding_and_streaming_pending(tmp_path):
    m = FrameStereoSELD(CLASSES_16, use_pretrained_eat=False).eval()
    ckpt = tmp_path / "dummy_v1.pt"
    torch.save({
        "state": m.state_dict(),
        "classes": CLASSES_16,
        "sad_threshold": 0.25,
        "class_thresholds": {c: 0.4 for c in CLASSES_16},
    }, ckpt)

    ad = StereoV1Adapter("cpu", ckpt_path=ckpt, use_cuda_graph=False, causal_frames=0)
    sed_lg = np.full((20, 16), -5.0, dtype=np.float32)
    sed_lg[0:2, 7] = 3.0   # Gunshot only in early frames 0..1 (outside trailing 4 frames)
    sad_lg = np.full((20, 1), -3.0, dtype=np.float32)
    sad_lg[0:2, 0] = 2.0
    sad_lg[16:20, 0] = 2.0  # Active trailing frames, but class only early
    acc = np.zeros((20, 16, 3), dtype=np.float32)
    acc[..., 0] = 1.0
    acc[..., 2] = 5.0

    full_out = ad._decode_one(sed_lg, sad_lg, acc, rms=0.2)
    assert full_out[0]["scores"]["Gunshot"] > 0.9

    ad.set_causal_frames(4)
    causal_out = ad._decode_one(sed_lg, sad_lg, acc, rms=0.2)
    assert causal_out[0]["scores"]["Gunshot"] < 0.05

    # Verify config validation + Analyzer propagation + streaming emit_pending
    bad_cfg = tmp_path / "bad_causal.json"
    bad_cfg.write_text('{"stream_causal_frames": -1}', encoding="utf-8")
    with pytest.raises(SystemExit):
        load_config(bad_cfg)

    class StubJoint:
        def __init__(self):
            self.causal = None
            self.seq = [
                (0.05, 0.05),  # quiet
                (0.05, 0.05),  # quiet
                (0.85, 0.85),  # new sound arrives -> 3-hop median still 0.05 -> pending=True!
                (0.85, 0.85),  # confirmed!
            ]
            self.i = 0

        def set_causal_frames(self, n: int) -> None:
            self.causal = n

        def predict(self, audio, sr):
            sc, sad = self.seq[min(self.i, len(self.seq) - 1)]
            self.i += 1
            return [{"class": "Gunshot", "scores": {"Gunshot": sc}, "azimuth": 35.0, "distance": 6.0, "sad": sad}]

    stub = StubJoint()
    cfg = AnalyzerConfig(
        streaming_mode=True,
        stream_causal_frames=4,
        stream_median_hops=3,
        stream_sad_threshold=0.25,
        emit_pending=True,
        default_threshold=0.4,
    )
    an = Analyzer(stub, stub, "frame_stereo_seld", cfg)
    assert stub.causal == 4

    win = np.full((SR, 2), 0.1, dtype=np.float32)
    _, ev0 = an.process(win, SR, 0.0)
    _, ev1 = an.process(win, SR, 0.1)
    _, ev2 = an.process(win, SR, 0.2)
    _, ev3 = an.process(win, SR, 0.3)
    assert ev0 == [] and ev1 == []
    assert len(ev2) == 1 and ev2[0].pending is True and ev2[0].cls == "Other" and ev2[0].az == pytest.approx(35.0)
    assert len(ev3) == 1 and ev3[0].pending is False and ev3[0].cls == "Gunshot"


def test_surround71_causal_and_hybrid_graceful_fallback(tmp_path):
    m71 = FrameSurround71SELD(CLASSES_16, use_pretrained_mn40=False).eval()
    ckpt71 = tmp_path / "dummy_71.pt"
    torch.save({
        "state": m71.state_dict(),
        "classes": CLASSES_16,
        "sad_threshold": 0.25,
        "class_thresholds": {c: 0.4 for c in CLASSES_16},
    }, ckpt71)
    ad71 = Surround71Adapter("cpu", ckpt_path=ckpt71, use_cuda_graph=False, causal_frames=4)
    assert ad71.causal_frames == 4
    ad71.set_causal_frames(6)
    assert ad71.causal_frames == 6

    # Graceful fallback when the large local weights (HaloOverlay/training/weights) are missing -> falls back to tracked mn10_game + physics peaks
    with (
        mock.patch("halo_analyzer.models.head_strong_ensemble.Adapter", side_effect=FileNotFoundError("no strong")),
        mock.patch("halo_analyzer.models.frame_surround71_seld.Adapter", side_effect=FileNotFoundError("no 71 seld")),
    ):
        from halo_analyzer.models.head_surround71_hybrid import Adapter as H71Adapter

        hyb = H71Adapter(device="cpu", use_cuda_graph=False)
        assert hyb.supports_surround is True
        assert hyb.fb_certainty == pytest.approx(1.0)
        assert hyb._strong_ens is False and hyb.seld is None

        # Warmup 1ch + 8ch 360-deg prediction (-135 deg rear-left channel BL=4)
        warm = hyb.predict(np.zeros((SR, 1), dtype=np.float32), SR)
        assert isinstance(warm, list) and len(warm) >= 1

        sig8 = np.zeros((SR, 8), dtype=np.float32)
        t = np.linspace(0, 1.0, SR, endpoint=False, dtype=np.float32)
        sig8[-int(0.25 * SR):, 4] = 0.35 * np.sin(2.0 * np.pi * 600.0 * t[-int(0.25 * SR):])
        res = hyb.predict(sig8, SR)
        assert res[0]["distance"] is None and res[0]["sad"] is None
        assert abs(abs(res[0]["azimuth"]) - 150.0) < 25.0


def test_frame_stereo_seld_v2_and_strong_hybrid_cleanup(tmp_path):
    from halo_analyzer.models import head_strong_hybrid_seld

    assert not hasattr(head_strong_hybrid_seld.Adapter, "ens_default_weight")
    with pytest.raises(ValueError, match="seld_version"):
        head_strong_hybrid_seld.Adapter(device="cpu", use_cuda_graph=False, seld_version="invalid")

    m = FrameStereoSELDV2(CLASSES_16, use_pretrained_mn40=False).eval()
    x = torch.randn(2, 2, 32000)
    with torch.no_grad():
        sed, sad, acc = m(x)
    assert sed.shape == (2, 20, 16) and sad.shape == (2, 20, 1) and acc.shape == (2, 20, 16, 3)
    assert bool((acc[..., 0] >= 0.0).all()) and bool((acc[..., 0] <= 1.0).all())
    assert bool((acc[..., 1] >= -1.0).all()) and bool((acc[..., 1] <= 1.0).all())
    assert bool((acc[..., 2] >= 1.0).all()) and bool((acc[..., 2] <= 40.0).all())

    ckpt = tmp_path / "dummy_v2.pt"
    torch.save({
        "state": m.state_dict(),
        "classes": CLASSES_16,
        "sad_threshold": 0.25,
        "class_thresholds": {c: 0.4 for c in CLASSES_16},
    }, ckpt)
    ad = StereoV2Adapter("cpu", ckpt_path=ckpt, use_cuda_graph=False, causal_frames=4)
    assert ad.causal_frames == 4
    out = ad.predict(np.zeros((SR, 2), dtype=np.float32), SR)
    assert 1 <= len(out) <= 3 and len(out[0]["scores"]) == 16


def test_spatial_tse_unet_film_and_pipeline_wiring(tmp_path):
    tse_m = SpatialTSE().eval()
    n_params = sum(p.numel() for p in tse_m.parameters())
    assert 2_000_000 <= n_params <= 4_000_000

    # Zero-init FiLM starts as identity; once FiLM weights are non-zero (e.g. trained), -45 vs +45 must differ
    for mod in tse_m.modules():
        if hasattr(mod, "film") and isinstance(mod.film, torch.nn.Linear):
            torch.nn.init.normal_(mod.film.weight, std=0.05)

    t = torch.linspace(0, 1.0, 32000)
    st = torch.stack([0.2 * torch.sin(2 * np.pi * 440 * t), 0.2 * torch.sin(2 * np.pi * 1100 * t)], dim=0).unsqueeze(0)
    with torch.no_grad():
        y_l = tse_m(st, torch.tensor([-45.0]))
        y_r = tse_m(st, torch.tensor([45.0]))
    assert y_l.shape == (1, 32000) and y_r.shape == (1, 32000)
    assert float((y_l - y_r).abs().max()) > 1e-4

    ckpt = tmp_path / "dummy_tse.pt"
    torch.save({"state": tse_m.state_dict(), "chans": [32, 64, 128, 192]}, ckpt)
    ad_tse = SpatialTSEAdapter("cpu", ckpt_path=ckpt, use_cuda_graph=False)
    mixes = ad_tse.extract_batch(np.zeros((SR, 2), dtype=np.float32), SR, [-35.0, 40.0])
    assert len(mixes) == 2 and mixes[0].shape == (32000, 1)

    # Verify Analyzer dispatches to tse.extract_batch when spatial_tse=True and 2+ separated sources
    class DummyClf:
        def predict_batch(self, clips, sr):
            return [[{"class": "Gunshot", "scores": {"Gunshot": 0.9}}] for _ in clips]

        def predict(self, clip, sr):
            return self.predict_batch([clip], sr)[0]

    class DummySpa:
        def predict(self, audio, sr):
            return [{"azimuth": -40.0, "distance": 5.0}, {"azimuth": 45.0, "distance": 6.0}]

    called = {"n": 0}
    orig_ex = ad_tse.extract_batch

    def spy_ex(audio, sr, azs):
        called["n"] += 1
        return orig_ex(audio, sr, azs)

    ad_tse.extract_batch = spy_ex
    cfg = AnalyzerConfig(spatial_tse=True, default_threshold=0.4)
    an = Analyzer(DummyClf(), DummySpa(), "gcc_phat", cfg, tse=ad_tse)
    for k in range(3):
        an.process(np.zeros((SR, 2), dtype=np.float32), SR, k * 0.1)
    burst = np.zeros((SR, 2), dtype=np.float32)
    burst[-int(0.2 * SR):] = 0.25
    mode, events = an.process(burst, SR, 0.3)
    assert mode == "stereo" and called["n"] == 1 and len(events) >= 1
