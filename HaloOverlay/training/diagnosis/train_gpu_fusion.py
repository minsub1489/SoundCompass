"""Exp A: Gated Multi-Backbone Fusion MLP (CLAP larger_general 512-dim + EfficientAT mn10 960-dim).

Trained ONLY on data_train (j3) + collect_train clean45 (j10, no halomix_).
Checkpointed ONLY on data_val (0.5 * top1 + 0.5 * macro_f1). Never touches test splits during training.
Saves: HaloOverlay/training/weights/heads/fusion_clap_eat.pt (and compact copy to HaloOverlay/analyzer/.../weights/).
"""
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF
import torchaudio.transforms as AT

ROOT = Path(__file__).resolve().parents[3]
ME = ROOT / "HaloOverlay" / "training"
AN = ROOT / "HaloOverlay" / "analyzer"
os.environ.setdefault("HF_HOME", str(ME / "hf-cache"))

sys.path.insert(0, str(AN))
sys.path.insert(0, str(ME))
sys.path.insert(0, str(ME / "diagnosis"))

from adapters._common import CLASSES  # noqa: E402
from eval_gpu_classifier import (  # noqa: E402
    compute_macro_f1,
    compute_top1,
    evaluate_adapter,
    format_summary_row,
    load_all_eval_datasets,
)
from halo_analyzer.models.efficientat.model import get_model  # noqa: E402
from halo_analyzer.models.efficientat.preprocess import AugmentMelSTFT  # noqa: E402
from halo_analyzer.models.head_clap_general_game import _load_clap  # noqa: E402
from train_gpu_clap_ft import ClapGpuFrontend  # noqa: E402

N_CLASSES = len(CLASSES)
CACHE_DIR = ME / "diagnosis" / "game_feats"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class GatedFusionHead(nn.Module):
    def __init__(self, dim_clap: int = 512, dim_eat: int = 960, hidden: int = 384, n_classes: int = N_CLASSES):
        super().__init__()
        self.ln_clap = nn.LayerNorm(dim_clap)
        self.ln_eat = nn.LayerNorm(dim_eat)
        self.proj_clap = nn.Sequential(nn.Linear(dim_clap, hidden), nn.GELU(), nn.Dropout(0.15))
        self.proj_eat = nn.Sequential(nn.Linear(dim_eat, hidden), nn.GELU(), nn.Dropout(0.15))
        self.gate = nn.Sequential(nn.Linear(hidden * 2, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 2))
        self.fuse_proj = nn.Linear(hidden * 2, hidden)
        self.norm_mid = nn.LayerNorm(hidden)
        self.res_block = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden, hidden),
        )
        self.out_norm = nn.LayerNorm(hidden)
        self.drop_out = nn.Dropout(0.2)
        self.classifier = nn.Linear(hidden, n_classes)

    def forward(self, x_clap: torch.Tensor, x_eat: torch.Tensor) -> torch.Tensor:
        hc = self.proj_clap(self.ln_clap(x_clap))
        he = self.proj_eat(self.ln_eat(x_eat))
        cat = torch.cat([hc, he], dim=-1)
        w = torch.softmax(self.gate(cat), dim=-1)
        gated = w[:, 0:1] * hc + w[:, 1:2] * he
        h = self.norm_mid(gated + 0.5 * self.fuse_proj(cat))
        h = self.out_norm(h + self.res_block(h))
        return self.classifier(self.drop_out(h))


class DualBackboneExtractor:
    def __init__(self, device: str):
        from transformers import ClapModel, ClapProcessor

        self.device = torch.device(device)
        self.eat = get_model(width_mult=1.0, pretrained_name="mn10_as").to(self.device).eval().requires_grad_(False)
        self.mel = AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320).to(self.device).eval().requires_grad_(False)
        clap_proc, clap_m = _load_clap(ClapModel, ClapProcessor)
        self.clap_fe = ClapGpuFrontend(clap_proc.feature_extractor.mel_filters_slaney).to(self.device).eval().requires_grad_(False)
        self.clap = clap_m.to(self.device).eval().requires_grad_(False)
        self._res32: dict[int, AT.Resample] = {}
        self._res48: dict[int, AT.Resample] = {}

    def _to_32k_10s(self, mono_clips: list[np.ndarray], sr: int) -> torch.Tensor:
        tensors = []
        for a in mono_clips:
            t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))[None].to(self.device)
            if sr != 32000:
                res = self._res32.get(sr)
                if res is None:
                    res = AT.Resample(sr, 32000).to(self.device)
                    self._res32[sr] = res
                t = res(t)
            tensors.append(F.pad(t, (0, max(0, 10 * 32000 - t.shape[-1]))))
        return torch.cat(tensors, dim=0)

    def _to_48k_batch(self, mono_clips: list[np.ndarray], sr: int) -> torch.Tensor:
        tensors = []
        for a in mono_clips:
            t = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(self.device)
            if sr != 48000:
                res = self._res48.get(sr)
                if res is None:
                    res = AT.Resample(sr, 48000).to(self.device)
                    self._res48[sr] = res
                t = res(t)
            tensors.append(t)
        max_len = max(t.shape[0] for t in tensors)
        return torch.stack([F.pad(t, (0, max_len - t.shape[0])) for t in tensors], dim=0)

    @torch.no_grad()
    def extract_pair_batch(self, audios: list[np.ndarray], sr: int) -> tuple[torch.Tensor, torch.Tensor]:
        monos = [np.asarray(a, np.float32).mean(axis=1) if np.asarray(a).ndim == 2 else np.asarray(a, np.float32) for a in audios]
        x32 = self._to_32k_10s(monos, sr)
        x48 = self._to_48k_batch(monos, sr)
        mel_eat = self.mel(x32).unsqueeze(1)
        feat, il = self.clap_fe(x48)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
            _, f_eat = self.eat(mel_eat)
        clap_dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        with torch.amp.autocast("cuda", dtype=clap_dtype, enabled=(self.device.type == "cuda" and clap_dtype == torch.bfloat16)):
            out = self.clap.get_audio_features(input_features=feat, is_longer=il)
            f_clap = F.normalize((out if torch.is_tensor(out) else out.pooler_output).float(), dim=-1)
        return f_clap, f_eat.float()


class FusionEvalAdapter:
    def __init__(self, extractor: DualBackboneExtractor, head: GatedFusionHead):
        self.extractor = extractor
        self.head = head.eval()

    @torch.no_grad()
    def predict_probs_batch(self, audios: list[np.ndarray], sr: int) -> np.ndarray:
        fc, fe = self.extractor.extract_pair_batch(audios, sr)
        return torch.sigmoid(self.head(fc, fe)).cpu().numpy()

    @torch.no_grad()
    def predict_batch(self, audios: list[np.ndarray], sr: int) -> list[list[dict]]:
        probs = self.predict_probs_batch(audios, sr)
        out = []
        for p in probs:
            order = np.argsort(-p)
            picks = [order[0]] + [i for i in order[1:3] if p[i] > 0.5]
            scores = {c: float(v) for c, v in zip(CLASSES, p)}
            out.append([{"class": CLASSES[i], "scores": scores, "azimuth": None, "distance": None} for i in picks])
        return out

    @torch.no_grad()
    def predict(self, audio, sr: int) -> list[dict]:
        return self.predict_batch([audio], sr)[0]


def load_clean45_collect_train(extractor: DualBackboneExtractor, jitters: int = 10):
    cache = CACHE_DIR / f"gpu_clean45_clap_eat_j{jitters}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["x_clap"], z["x_eat"], z["y"]

    d = pd.read_csv(ME / "diagnosis" / "surround71" / "collect_train" / "labels.csv")
    d = d[d.clean45 & ~d.file.astype(str).str.startswith("halomix_")].reset_index(drop=True)
    rng = np.random.default_rng(0)
    clips, ys = [], []
    base = ME / "diagnosis" / "surround71" / "collect_train" / "clips"
    for r in d.itertuples():
        x, sr = sf.read(str(base / r.file), dtype="float32", always_2d=True)
        y = np.zeros(N_CLASSES, dtype=np.float32)
        y[CLASSES.index(r.cls)] = 1.0
        offs = [0.0] + [float(rng.uniform(-0.25, 0.35)) for _ in range(jitters - 1)]
        for off in offs:
            a0 = max(0, int(round((0.25 + off) * sr)))
            piece = np.zeros(sr, dtype=np.float32)
            chunk = x[a0:a0 + sr].mean(axis=1)
            piece[:len(chunk)] = chunk
            clips.append(piece)
            ys.append(y)

    fcs, fes = [], []
    for i in range(0, len(clips), 32):
        fc, fe = extractor.extract_pair_batch(clips[i:i + 32], 48000)
        fcs.append(fc.cpu().numpy())
        fes.append(fe.cpu().numpy())
    xc = np.concatenate(fcs, axis=0)
    xe = np.concatenate(fes, axis=0)
    Y = np.stack(ys)
    np.savez(cache, x_clap=xc, x_eat=xe, y=Y)
    return xc, xe, Y


def focal_bce_loss(logits: torch.Tensor, targets: torch.Tensor, pos_weight: torch.Tensor,
                   label_smooth: float = 0.02, gamma: float = 1.5) -> torch.Tensor:
    y_s = targets * (1.0 - label_smooth) + 0.5 * label_smooth
    bce = F.binary_cross_entropy_with_logits(logits, y_s, pos_weight=pos_weight, reduction="none")
    probs = torch.sigmoid(logits)
    pt = probs * targets + (1.0 - probs) * (1.0 - targets)
    focal = ((1.0 - pt).clamp(min=1e-4) ** gamma) * bce
    return (0.5 * bce + 0.5 * focal).mean()


def main():
    extractor = DualBackboneExtractor(DEVICE)

    c_tr = np.load(ME / "features" / "clap_general_data_train_j3.npz")
    e_tr = np.load(ME / "features" / "efficientat_mn10_data_train_j3.npz")
    c_va = np.load(ME / "features" / "clap_general_data_val_j1.npz")
    e_va = np.load(ME / "features" / "efficientat_mn10_data_val_j1.npz")
    assert np.array_equal(c_tr["y"], e_tr["y"]), "Mismatch between CLAP and EAT train targets"
    assert np.array_equal(c_va["y"], e_va["y"]), "Mismatch between CLAP and EAT val targets"

    gc_tr, ge_tr, gy_tr = load_clean45_collect_train(extractor, jitters=10)
    xc_tr = np.concatenate([c_tr["x"], gc_tr], axis=0)
    xe_tr = np.concatenate([e_tr["x"], ge_tr], axis=0)
    y_tr = np.concatenate([c_tr["y"], gy_tr], axis=0)

    xc_va, xe_va, y_va = c_va["x"], e_va["x"], c_va["y"]
    assert np.isfinite(xc_tr).all() and np.isfinite(xe_tr).all(), "Non-finite training features!"
    print(f"Train samples: {len(y_tr)} (public {len(c_tr['y'])} + game clean45 {len(gy_tr)}), Val: {len(y_va)}", flush=True)

    torch.manual_seed(0)
    np_rng = np.random.default_rng(0)
    net = GatedFusionHead(xc_tr.shape[1], xe_tr.shape[1], hidden=384).to(DEVICE)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    epochs = 60
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    pos = torch.tensor(y_tr.mean(0), device=DEVICE)
    pos_weight = ((1.0 - pos) / pos.clamp(min=1e-3)).sqrt()

    Xc_t = torch.tensor(xc_tr, dtype=torch.float32, device=DEVICE)
    Xe_t = torch.tensor(xe_tr, dtype=torch.float32, device=DEVICE)
    Y_t = torch.tensor(y_tr, dtype=torch.float32, device=DEVICE)
    Xc_v = torch.tensor(xc_va, dtype=torch.float32, device=DEVICE)
    Xe_v = torch.tensor(xe_va, dtype=torch.float32, device=DEVICE)

    best_score, best_ep, best_state = -1.0, -1, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Y_t), device=DEVICE)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            xb_c, xb_e, yb = Xc_t[b], Xe_t[b], Y_t[b]
            if np_rng.random() < 0.5:
                lam = float(np_rng.beta(0.4, 0.4))
                idx2 = torch.randperm(len(b), device=DEVICE)
                xb_c = F.normalize(lam * xb_c + (1.0 - lam) * xb_c[idx2], dim=-1)
                xb_e = lam * xb_e + (1.0 - lam) * xb_e[idx2]
                yb = torch.maximum(yb, yb[idx2]) if 0.25 < lam < 0.75 else (lam * yb + (1.0 - lam) * yb[idx2])
            opt.zero_grad()
            loss = focal_bce_loss(net(xb_c, xb_e), yb, pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), net.parameters()):
                    pe.mul_(0.995).add_(pn, alpha=0.005)
        sched.step()

        ema.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(ema(Xc_v, Xe_v)).cpu().numpy()
        t1 = compute_top1(p_va, y_va)
        mf1 = compute_macro_f1(p_va, y_va)
        sc = 0.5 * t1 + 0.5 * mf1
        if sc > best_score:
            best_score, best_ep = sc, ep
            best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}

    net.load_state_dict(best_state)
    net.eval()
    print(f"Best val (ep={best_ep}): score={best_score:.4f}", flush=True)

    payload = {
        "state": best_state,
        "dim_clap": int(xc_tr.shape[1]),
        "dim_eat": int(xe_tr.shape[1]),
        "hidden": 384,
        "classes": CLASSES,
        "epoch": best_ep,
        "val_score": best_score,
    }
    me_out = ME / "weights" / "heads" / "fusion_clap_eat.pt"
    an_out = AN / "halo_analyzer" / "models" / "weights" / "fusion_clap_eat.pt"
    me_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, me_out)
    torch.save(payload, an_out)
    print(f"Saved: {me_out} ({me_out.stat().st_size} B) and {an_out} ({an_out.stat().st_size} B)", flush=True)

    datasets = load_all_eval_datasets()
    eval_adapter = FusionEvalAdapter(extractor, net)
    row, row_cal = evaluate_adapter("fusion_clap_eat", eval_adapter, datasets, return_both=True)
    print(format_summary_row(row), flush=True)
    print(format_summary_row(row_cal), flush=True)
    print(f"  per-class collect_test 1.0s: { {k: round(v, 3) for k, v in row['collect_per_class_1s'].items()} }", flush=True)
    (ME / "diagnosis" / "gpu_exp_a_fusion.json").write_text(json.dumps([row, row_cal], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
