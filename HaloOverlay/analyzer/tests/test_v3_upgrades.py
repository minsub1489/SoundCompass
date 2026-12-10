from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from halo_analyzer.__main__ import load_config  # noqa: E402
from halo_analyzer.adapters import load_adapter  # noqa: E402
from halo_analyzer.models.frame_surround71_seld import (  # noqa: E402
    Adapter as Surround71Adapter,
    FrameSurround71SELD,
    Surround71SpatialExtractor,
    _map_to_8ch,
)
from halo_analyzer.models.jss_separator import JointSepSEDModel, JointSeparatorSED  # noqa: E402
from halo_analyzer.pipeline import Analyzer, AnalyzerConfig  # noqa: E402

SR = 48000
CLASSES_16 = [
    "Alarm", "Dog", "Door", "Explosion", "Fire", "Footstep", "GlassBreak", "Gunshot",
    "Hiss", "Impact", "Item", "MetalHit", "Reload", "Vehicle", "Voice", "Whoosh",
]
MIRROR_71 = [1, 0, 2, 3, 5, 4, 7, 6]


def test_surround71_extractor_symmetry_and_51_mapping():
    ext = Surround71SpatialExtractor().eval()
    rng = np.random.default_rng(5)
    x = torch.from_numpy(rng.normal(0, 0.2, (2, 8, 32000)).astype(np.float32))
    with torch.no_grad():
        f1 = ext(x)
        f2 = ext(x[:, MIRROR_71])
    assert f1.shape == (2, 10, 64, 100)
    assert torch.allclose(f1[:, 7], f2[:, 7], atol=1e-5)    # E_x unchanged under L<->R mirror
    assert torch.allclose(f1[:, 8], -f2[:, 8], atol=1e-5)   # E_y flips sign under L<->R mirror
    assert torch.allclose(f1[:, 9], f2[:, 9], atol=1e-5)    # concentration unchanged
    assert float(f1[:, 9].min()) >= 0.0 and float(f1[:, 9].max()) <= 1.001

    # 6ch 5.1 -> 8ch 7.1 energy-preserving mapping
    a51 = rng.normal(0, 0.2, (4800, 6)).astype(np.float32)
    m8 = _map_to_8ch(a51)
    assert m8.shape == (8, 4800)
    assert float(np.sum(m8 ** 2)) == pytest.approx(float(np.sum(a51 ** 2)), rel=1e-4)


def test_surround71_pipeline_dispatch_and_trained_load(tmp_path):
    model = FrameSurround71SELD(CLASSES_16, use_pretrained_mn40=False).eval()
    x8 = torch.randn(1, 8, 32000)
    with torch.no_grad():
        sed, sad, acc = model(x8)
    assert sed.shape == (1, 20, 16) and sad.shape == (1, 20, 1) and acc.shape == (1, 20, 16, 3)

    ckpt = tmp_path / "dummy_71.pt"
    torch.save({
        "state": model.state_dict(),
        "classes": CLASSES_16,
        "sad_threshold": 0.0,
        "class_thresholds": {c: 0.05 for c in CLASSES_16},
    }, ckpt)
    ad = Surround71Adapter("cpu", ckpt_path=ckpt, use_cuda_graph=False)
    # Override predict to emit rear azimuth +145 deg to verify _fold_front is NOT applied (fb=1.0)
    calls = {"n": 0}

    def fake_predict(audio, sr):
        calls["n"] += 1
        assert audio.shape[1] in (6, 8)
        return [{"class": "Gunshot", "scores": {c: (0.9 if c == "Gunshot" else 0.01) for c in CLASSES_16}, "azimuth": 145.0, "distance": 7.5, "sad": 0.9}]

    ad.predict = fake_predict
    cfg = AnalyzerConfig(class_map={"Whoosh": "Throwable", "MetalHit": "Throwable", "Hiss": "Throwable"})
    an = Analyzer(ad, ad, "frame_surround71_seld", cfg)

    # Test both 8ch (7.1) and 6ch (5.1) surround dispatch
    for n_ch in (8, 6):
        calls["n"] = 0
        an = Analyzer(ad, ad, "frame_surround71_seld", cfg)
        for k in range(3):
            an.process(np.zeros((SR, n_ch), dtype=np.float32), SR, k * 0.1)
        burst = np.zeros((SR, n_ch), dtype=np.float32)
        burst[-int(0.2 * SR):] = 0.25
        calls["n"] = 0
        mode, events = an.process(burst, SR, 0.3)
        assert mode == "surround" and calls["n"] == 1
        assert len(events) == 1
        assert events[0].az == pytest.approx(145.0, abs=0.5)
        assert events[0].fb == pytest.approx(1.0)
        assert events[0].dist_m == pytest.approx(7.5)


def test_streaming_mode_median_glitch_rejection_hysteresis_and_config(tmp_path):
    bad_cfg = tmp_path / "bad_stream.json"
    bad_cfg.write_text('{"stream_median_hops": 0}', encoding="utf-8")
    with pytest.raises(SystemExit):
        load_config(bad_cfg)
    bad_cfg.write_text('{"stream_hysteresis_ratio": 1.5}', encoding="utf-8")
    with pytest.raises(SystemExit):
        load_config(bad_cfg)

    class SeqAdapter:
        def __init__(self, seq):
            self.seq = list(seq)
            self.i = 0

        def predict(self, audio, sr):
            s = self.seq[min(self.i, len(self.seq) - 1)]
            self.i += 1
            return [{"class": "Gunshot", "scores": {"Gunshot": s, "Door": 0.05}, "azimuth": 25.0, "distance": 6.0, "sad": 0.9 if s > 0.1 else 0.05}]

    # Hop 0..1: 0.05, Hop 2: single-hop glitch 0.95 -> median(0.05,0.05,0.95)=0.05 (rejected!)
    # Hop 3..4: real 0.80, 0.80 -> median >= 0.4 -> emits immediately!
    # Hop 5: drops to 0.32 -> median(0.80,0.80,0.32)=0.80 -> Hop 6: 0.32 -> median=0.32 >= 0.4*0.65=0.26 (hysteresis!)
    seq = [0.05, 0.05, 0.95, 0.05, 0.80, 0.80, 0.32, 0.32, 0.05, 0.05, 0.05]
    ad = SeqAdapter(seq)
    cfg = AnalyzerConfig(
        streaming_mode=True,
        stream_median_hops=3,
        stream_hysteresis_ratio=0.65,
        stream_sad_threshold=0.25,
        default_threshold=0.4,
    )
    an = Analyzer(ad, ad, "frame_stereo_seld", cfg)
    win = np.full((SR, 2), 0.1, dtype=np.float32)

    emitted = []
    for k in range(len(seq)):
        _, evs = an.process(win, SR, k * 0.1)
        emitted.append([e.cls for e in evs])

    assert emitted[2] == []          # Single-hop glitch rejected by 3-hop median!
    assert emitted[3] == []          # Not sustained yet
    assert emitted[5] == ["Gunshot"] # Real 2-hop event emitted immediately without OnsetGate delay!
    assert emitted[7] == ["Gunshot"] # Hysteresis sustains at 0.32 >= 0.4 * 0.65
    assert emitted[10] == []         # Clears cleanly when median drops below sustain threshold


def test_jss_model_and_trained_strong_adapters(tmp_path):
    m = JointSepSEDModel(CLASSES_16, use_pretrained_eat=False).eval()
    x = torch.randn(1, 2, 32000)
    with torch.no_grad():
        st, sa, ss, ma, ms = m(x)
    assert st.shape == (1, 3, 32000) and sa.shape == (1, 3, 1) and ss.shape == (1, 3, 16)

    ckpt = tmp_path / "dummy_jss.pt"
    torch.save({"state": m.state_dict(), "classes": CLASSES_16, "act_threshold": 0.99}, ckpt)
    sep = JointSeparatorSED(device="cpu", ckpt_path=ckpt)
    stems, stem_scores, mix_scores = sep.separate_and_classify(np.random.default_rng(0).normal(0, 0.1, (SR, 2)).astype(np.float32), SR)
    # With act_threshold=0.99, inactive/low-confidence stems are suppressed
    assert len(stems) == len(stem_scores) <= 3 and len(mix_scores) == 16

    me = Path(__file__).resolve().parents[3] / "HaloOverlay" / "training"
    weights_dir = Path(__file__).resolve().parents[1] / "halo_analyzer" / "models" / "weights"
    if not (weights_dir / "strong_ensemble_ft.pt").is_file():
        pytest.skip("strong_ensemble_ft.pt not trained yet")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    strong = load_adapter("head_strong_ensemble", me, dev)
    assert strong.predict(np.zeros((SR, 2), dtype=np.float32), SR)[0]["class"] in CLASSES_16

    from halo_analyzer.models.frame_stereo_seld import BUNDLED_CKPT, FALLBACK_CKPT
    if BUNDLED_CKPT.is_file() or FALLBACK_CKPT.is_file():
        hyb = load_adapter("head_strong_hybrid_seld", me, dev)
        res = hyb.predict(np.random.default_rng(1).normal(0, 0.2, (SR, 2)).astype(np.float32), SR)
        assert len(res) >= 1 and res[0]["azimuth"] is not None and res[0]["distance"] is not None
