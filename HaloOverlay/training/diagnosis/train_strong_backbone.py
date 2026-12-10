"""M2: Train #1 Strongest Stereo Backbone Tier (EAT-large + EfficientAT mn40_as_ext + GatedFusionHead).

STRICT ZERO LEAKAGE:
  - Uses ONLY OnlineSynth2H(split="train") (7,200 s/epoch), data_train (6,000), & collect_train clean45 (no halomix_).
  - Selects checkpoints, ablates optional CLAP fusion, and calibrates [0.25, 0.55] thresholds strictly on data_val (1,200).
  - NEVER touches split=="test", data_test2_*, collect_test, or collect_map.

Saves:
  - HaloOverlay/training/weights/eat_strong_ft.pt (LoRA + last-2-blocks + pool + head)
  - HaloOverlay/training/weights/efficientat_mn40_ft.pt (upper features[13..16] non-BN + head)
  - HaloOverlay/analyzer/halo_analyzer/models/weights/strong_ensemble_ft.pt (< 10 MB head + calibrated thresholds)
  - HaloOverlay/training/weights/heads/strong_ensemble_ft.pt (mirror)
"""
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as AT

ROOT = Path(__file__).resolve().parents[3]
ME = ROOT / "HaloOverlay" / "training"
AN = ROOT / "HaloOverlay" / "analyzer"
os.environ.setdefault("HF_HOME", str(ME / "hf-cache"))

sys.path.insert(0, str(AN))
sys.path.insert(0, str(ME))
sys.path.insert(0, str(ME / "diagnosis"))

from adapters._common import CLASSES  # noqa: E402
from eval_gpu_classifier import calibrate_class_thresholds, compute_macro_f1, compute_top1  # noqa: E402
from halo_analyzer.models.eat_backbone import (  # noqa: E402
    AttentiveTokenPool,
    EatMelFrontend,
    apply_eat_lora,
    load_eat_from_snapshot,
)
from halo_analyzer.models.efficientat.model import get_model  # noqa: E402
from halo_analyzer.models.efficientat.preprocess import AugmentMelSTFT  # noqa: E402
from online_synth_2h import OnlineSynth2H  # noqa: E402
from train_2026_frame_seld import load_collect_train_clean, load_data_train_strong, load_val_data_and_zt  # noqa: E402
from train_neural_separator import load_stem_pools  # noqa: E402

SR = 32000
EAT_SR = 16000
TARGET_SAMPLES = SR
N_CLASSES = len(CLASSES)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def find_eat_large_snapshot() -> Path:
    hub = ME / "hf-cache" / "hub" / "models--worstchan--EAT-large_epoch20_finetune_AS2M" / "snapshots"
    if hub.exists():
        snaps = sorted(p for p in hub.iterdir() if p.is_dir())
        if snaps:
            return snaps[0]
    from huggingface_hub import snapshot_download
    return Path(snapshot_download("worstchan/EAT-large_epoch20_finetune_AS2M"))


def freeze_all_bn(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()
            m.requires_grad_(False)


class StrongGatedFusionHead(nn.Module):
    """Compact < 10 MB gated fusion head over EAT-large (1024) + mn40_as_ext (3840) [+ optional CLAP (512)]."""

    def __init__(self, dim_eat: int = 1024, dim_mn40: int = 3840, dim_clap: int = 0, hidden: int = 320, n_cls: int = N_CLASSES):
        super().__init__()
        self.dim_clap = int(dim_clap)
        n_branches = 3 if dim_clap > 0 else 2
        self.ln_eat = nn.LayerNorm(dim_eat)
        self.ln_mn40 = nn.LayerNorm(dim_mn40)
        self.proj_eat = nn.Sequential(nn.Linear(dim_eat, hidden), nn.GELU(), nn.Dropout(0.15))
        self.proj_mn40 = nn.Sequential(nn.Linear(dim_mn40, hidden), nn.GELU(), nn.Dropout(0.15))
        if dim_clap > 0:
            self.ln_clap = nn.LayerNorm(dim_clap)
            self.proj_clap = nn.Sequential(nn.Linear(dim_clap, hidden), nn.GELU(), nn.Dropout(0.15))
        self.gate = nn.Sequential(nn.Linear(hidden * n_branches, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, n_branches))
        self.fuse_proj = nn.Linear(hidden * n_branches, hidden)
        self.norm_mid = nn.LayerNorm(hidden)
        self.res_block = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.25), nn.Linear(hidden, hidden))
        self.out_norm = nn.LayerNorm(hidden)
        self.drop_out = nn.Dropout(0.2)
        self.classifier = nn.Linear(hidden, n_cls)

    def forward(self, x_eat: torch.Tensor, x_mn40: torch.Tensor, x_clap: torch.Tensor | None = None) -> torch.Tensor:
        he = self.proj_eat(self.ln_eat(x_eat))
        hm = self.proj_mn40(self.ln_mn40(x_mn40))
        feats = [he, hm]
        if self.dim_clap > 0 and x_clap is not None:
            feats.append(self.proj_clap(self.ln_clap(x_clap)))
        cat = torch.cat(feats, dim=-1)
        w = torch.softmax(self.gate(cat), dim=-1)
        gated = sum(w[:, i:i + 1] * f for i, f in enumerate(feats))
        h = self.norm_mid(gated + 0.5 * self.fuse_proj(cat))
        h = self.out_norm(h + self.res_block(h))
        return self.classifier(self.drop_out(h))


class EatClassifier(nn.Module):
    def __init__(self, snap_dir: Path, n_cls: int = N_CLASSES):
        super().__init__()
        self.resamp16 = AT.Resample(SR, EAT_SR)
        self.mel_fe = EatMelFrontend(target_patch_mult=16)
        self.eat, cfg = load_eat_from_snapshot(snap_dir, drop_classifier_head=True)
        self.embed_dim = int(cfg.embed_dim)
        self.pool = AttentiveTokenPool(self.embed_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Dropout(0.2),
            nn.Linear(self.embed_dim, 384),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(384, n_cls),
        )

    def forward_feat(self, mono_32k: torch.Tensor, spec_aug: bool = False) -> torch.Tensor:
        with torch.no_grad():
            w16 = self.resamp16(mono_32k.float())
            mel = self.mel_fe(w16)  # (B, 1, 112, 128) FP32
            if spec_aug and self.training:
                # Light SpecAugment on mel
                b, _, t, f = mel.shape
                for i in range(b):
                    if np.random.random() < 0.5:
                        fw = int(np.random.randint(4, 20))
                        f0 = int(np.random.randint(0, max(1, f - fw)))
                        mel[i, :, :, f0:f0 + fw] = 0.0
                        tw = int(np.random.randint(4, 18))
                        t0 = int(np.random.randint(0, max(1, t - tw)))
                        mel[i, :, t0:t0 + tw, :] = 0.0
        tokens = self.eat.extract_features(mel)
        return self.pool(tokens.float())

    def forward(self, mono_32k: torch.Tensor, spec_aug: bool = False) -> torch.Tensor:
        return self.head(self.forward_feat(mono_32k, spec_aug=spec_aug))


class Mn40Classifier(nn.Module):
    def __init__(self, n_cls: int = N_CLASSES):
        super().__init__()
        self.mel = AugmentMelSTFT(n_mels=128, sr=SR, win_length=800, hopsize=320)
        self.mn = get_model(width_mult=4.0, pretrained_name="mn40_as_ext")
        self.head = nn.Sequential(
            nn.LayerNorm(3840),
            nn.Dropout(0.2),
            nn.Linear(3840, 384),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(384, n_cls),
        )

    def forward_feat(self, mono_32k: torch.Tensor, spec_aug: bool = False) -> torch.Tensor:
        with torch.no_grad():
            mel = self.mel(mono_32k.float()).unsqueeze(1)
            if spec_aug and self.training:
                b, _, f, t = mel.shape
                for i in range(b):
                    if np.random.random() < 0.5:
                        fw = int(np.random.randint(4, 20))
                        f0 = int(np.random.randint(0, max(1, f - fw)))
                        mel[i, :, f0:f0 + fw, :] = mel[i].mean()
                        tw = int(np.random.randint(4, 18))
                        t0 = int(np.random.randint(0, max(1, t - tw)))
                        mel[i, :, :, t0:t0 + tw] = mel[i].mean()
        _, feat = self.mn(mel)
        return feat.float()

    def forward(self, mono_32k: torch.Tensor, spec_aug: bool = False) -> torch.Tensor:
        return self.head(self.forward_feat(mono_32k, spec_aug=spec_aug))


def make_mixed_mono_batch(
    syn: OnlineSynth2H,
    dt_w_gpu: torch.Tensor,
    dt_ev: list[list[tuple]],
    col_w_gpu: torch.Tensor,
    col_cls: np.ndarray,
    batch_size: int,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """55% 2h online synth overlaps + 30% data_train + 15% collect_train clean45."""
    n_syn = int(round(batch_size * 0.55))
    n_dt = int(round(batch_size * 0.30))
    n_col = batch_size - n_syn - n_dt

    sb = syn.sample_batch(n_syn, rng, return_stems=False, include_zt=False)
    mono_syn = 0.5 * (sb["x"][:, 0] + sb["x"][:, 1])
    y_syn = sb["sed"].max(dim=1).values

    # data_train random 1.0s crops near onset
    n_dt_pool = len(dt_w_gpu)
    dt_x = torch.zeros((n_dt, TARGET_SAMPLES), dtype=torch.float32, device=DEVICE)
    dt_y = torch.zeros((n_dt, N_CLASSES), dtype=torch.float32, device=DEVICE)
    for i in range(n_dt):
        si = int(rng.integers(0, n_dt_pool))
        evs = dt_ev[si]
        min_on = min(e[1] for e in evs)
        t0 = float(np.clip(min_on - 0.05 + rng.uniform(-0.22, 0.22), 0.0, 0.99))
        s0 = int(round(t0 * SR))
        w = dt_w_gpu[si, :, s0:s0 + TARGET_SAMPLES].float()
        dt_x[i] = 0.5 * (w[0] + w[1])
        for cls_i, *_ in evs:
            dt_y[i, int(cls_i)] = 1.0

    # collect_train clean45
    n_col_pool = len(col_w_gpu)
    col_x = torch.zeros((n_col, TARGET_SAMPLES), dtype=torch.float32, device=DEVICE)
    col_y = torch.zeros((n_col, N_CLASSES), dtype=torch.float32, device=DEVICE)
    for i in range(n_col):
        ci = int(rng.integers(0, n_col_pool))
        w = col_w_gpu[ci].float()
        off = float(rng.uniform(-0.20, 0.30))
        s0 = max(0, min(len(w) - TARGET_SAMPLES, int(round((0.25 + off) * SR))))
        col_x[i] = w[s0:s0 + TARGET_SAMPLES]
        col_y[i, int(col_cls[ci])] = 1.0

    xb = torch.cat([mono_syn, dt_x, col_x], dim=0)
    yb = torch.cat([y_syn, dt_y, col_y], dim=0)

    # Random gain +/- 6 dB
    g = torch.from_numpy((10.0 ** (rng.uniform(-6.0, 6.0, size=(batch_size, 1)) / 20.0)).astype(np.float32)).to(DEVICE)
    xb = xb * g

    # Mild waveform Mixup (25% prob) for multi-source generalization
    if rng.random() < 0.25:
        perm = torch.randperm(batch_size, device=DEVICE)
        lam = float(rng.uniform(0.35, 0.65))
        xb = lam * xb + (1.0 - lam) * xb[perm]
        yb = torch.maximum(yb, yb[perm])
    return xb, yb


@torch.no_grad()
def eval_mono_classifier(model: nn.Module, val_mono: torch.Tensor, val_y: np.ndarray, amp_dtype) -> tuple[float, float, np.ndarray]:
    model.eval()
    logits_list = []
    for i in range(0, len(val_mono), 64):
        xb = val_mono[i:i + 64].to(DEVICE)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
            lg = model(xb, spec_aug=False)
        logits_list.append(lg.float().cpu())
    probs = torch.sigmoid(torch.cat(logits_list)).numpy()
    return compute_top1(probs, val_y), compute_macro_f1(probs, val_y, 0.4), probs


def train_stage_eat(syn, dt_w_gpu, dt_ev, col_w_gpu, col_cls, val_mono, val_y, snap_dir: Path, amp_dtype):
    print("\n=== Stage A: Fine-tuning EAT-large (LoRA r=16/a=32 + last 2 blocks + AttentivePool) ===", flush=True)
    model = EatClassifier(snap_dir).to(DEVICE)
    apply_eat_lora(model.eat, r=16, alpha=32.0, unfreeze_last_blocks=2)

    low_params, high_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("eat.blocks.22.") or name.startswith("eat.blocks.23."):
            low_params.append(p)
        else:
            high_params.append(p)
    print(f"  EAT trainable params: last2blocks={sum(p.numel() for p in low_params):,}, lora+pool+head={sum(p.numel() for p in high_params):,}", flush=True)

    epochs = 8
    steps_per_ep = 225  # 225 * 32 = 7,200 s (2.0 h/epoch)
    batch_size = 32
    opt = torch.optim.AdamW([
        {"params": low_params, "lr": 2.5e-5, "weight_decay": 1e-2},
        {"params": high_params, "lr": 2e-4, "weight_decay": 1e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    rng = np.random.default_rng(101)

    best_sc, best_ep, best_state = -1.0, -1, None
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        ep_loss = 0.0
        for _ in range(steps_per_ep):
            xb, yb = make_mixed_mono_batch(syn, dt_w_gpu, dt_ev, col_w_gpu, col_cls, batch_size, rng)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
                lg = model(xb, spec_aug=True)
            loss = F.binary_cross_entropy_with_logits(lg.float(), yb * 0.98 + 0.01)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), model.parameters()):
                    if pn.requires_grad:
                        pe.mul_(0.992).add_(pn, alpha=0.008)
            ep_loss += float(loss.item())
        sched.step()
        t1, mf1, _ = eval_mono_classifier(ema, val_mono, val_y, amp_dtype)
        sc = 0.60 * t1 + 0.40 * mf1
        print(f"  EAT ep {ep+1}/{epochs} ({time.perf_counter()-t0:.0f}s): loss={ep_loss/steps_per_ep:.4f} val_top1={t1:.4f} val_mf1={mf1:.4f}", flush=True)
        if sc > best_sc:
            best_sc, best_ep = sc, ep + 1
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in ema.state_dict().items()
                if ("lora_" in k or k.startswith("eat.blocks.22.") or k.startswith("eat.blocks.23.")
                    or k.startswith("eat.fc_norm.") or k.startswith("pool.") or k.startswith("head."))
            }

    out_path = ME / "weights" / "eat_strong_ft.pt"
    torch.save({
        "delta_state": best_state,
        "classes": CLASSES,
        "arch": "eat_large",
        "lora_r": 16,
        "lora_alpha": 32.0,
        "unfreeze_last_blocks": 2,
        "epoch": best_ep,
        "val_score": round(best_sc, 4),
    }, out_path)
    print(f"Saved EAT strong checkpoint -> {out_path} ({out_path.stat().st_size} B)", flush=True)
    # Load best delta into model for Stage C feature extraction
    model.load_state_dict(best_state, strict=False)
    model.eval().requires_grad_(False)
    return model


def train_stage_mn40(syn, dt_w_gpu, dt_ev, col_w_gpu, col_cls, val_mono, val_y, amp_dtype):
    print("\n=== Stage B: Fine-tuning EfficientAT mn40_as_ext (Frozen-BN .eval()) ===", flush=True)
    model = Mn40Classifier().to(DEVICE)
    model.mn.requires_grad_(False)
    freeze_all_bn(model.mn)
    bb_params = []
    for idx in range(13, len(model.mn.features)):
        for m in model.mn.features[idx].modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
                m.requires_grad_(False)
            elif len(list(m.children())) == 0:
                for p in m.parameters(recurse=False):
                    p.requires_grad_(True)
                    bb_params.append(p)
    head_params = list(model.head.parameters())
    print(f"  mn40 trainable params: feat[13..16]={sum(p.numel() for p in bb_params):,}, head={sum(p.numel() for p in head_params):,}", flush=True)

    epochs = 8
    steps_per_ep = 225  # 7,200 s (2.0 h/epoch)
    batch_size = 32
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": 4e-5, "weight_decay": 1e-2},
        {"params": head_params, "lr": 4e-4, "weight_decay": 1e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    freeze_all_bn(ema.mn)
    rng = np.random.default_rng(202)

    best_sc, best_ep, best_state = -1.0, -1, None
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        freeze_all_bn(model.mn)
        ep_loss = 0.0
        for _ in range(steps_per_ep):
            xb, yb = make_mixed_mono_batch(syn, dt_w_gpu, dt_ev, col_w_gpu, col_cls, batch_size, rng)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
                lg = model(xb, spec_aug=True)
            loss = F.binary_cross_entropy_with_logits(lg.float(), yb * 0.98 + 0.01)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), model.parameters()):
                    if pn.requires_grad:
                        pe.mul_(0.992).add_(pn, alpha=0.008)
            ep_loss += float(loss.item())
        sched.step()
        t1, mf1, _ = eval_mono_classifier(ema, val_mono, val_y, amp_dtype)
        sc = 0.60 * t1 + 0.40 * mf1
        print(f"  mn40 ep {ep+1}/{epochs} ({time.perf_counter()-t0:.0f}s): loss={ep_loss/steps_per_ep:.4f} val_top1={t1:.4f} val_mf1={mf1:.4f}", flush=True)
        if sc > best_sc:
            best_sc, best_ep = sc, ep + 1
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in ema.state_dict().items()
                if (k.startswith("head.") or any(k.startswith(f"mn.features.{i}.") for i in range(13, 17)))
            }

    out_path = ME / "weights" / "efficientat_mn40_ft.pt"
    torch.save({
        "delta_state": best_state,
        "classes": CLASSES,
        "arch": "mn40_as_ext",
        "epoch": best_ep,
        "val_score": round(best_sc, 4),
    }, out_path)
    print(f"Saved mn40 strong checkpoint -> {out_path} ({out_path.stat().st_size} B)", flush=True)
    model.load_state_dict(best_state, strict=False)
    model.eval().requires_grad_(False)
    freeze_all_bn(model.mn)
    return model


@torch.no_grad()
def extract_pair_features(eat_m: EatClassifier, mn_m: Mn40Classifier, wavs_32k: torch.Tensor, amp_dtype):
    f_e, f_m = [], []
    for i in range(0, len(wavs_32k), 64):
        xb = wavs_32k[i:i + 64].to(DEVICE)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
            fe = eat_m.forward_feat(xb, spec_aug=False)
            fm = mn_m.forward_feat(xb, spec_aug=False)
        f_e.append(fe.float().cpu())
        f_m.append(fm.float().cpu())
    return torch.cat(f_e, dim=0), torch.cat(f_m, dim=0)


def train_fusion_head(fe_tr, fm_tr, y_tr, fe_va, fm_va, y_va_t, y_va_np):
    torch.manual_seed(42)
    head = StrongGatedFusionHead(dim_eat=fe_tr.shape[1], dim_mn40=fm_tr.shape[1], dim_clap=0, hidden=320).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=8e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40, eta_min=2e-5)

    best_sc, best_state = -1.0, None
    fe_tr_g, fm_tr_g, y_tr_g = fe_tr.to(DEVICE), fm_tr.to(DEVICE), y_tr.to(DEVICE)
    fe_va_g, fm_va_g = fe_va.to(DEVICE), fm_va.to(DEVICE)
    for ep in range(40):
        head.train()
        perm = torch.randperm(len(fe_tr_g), device=DEVICE)
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            lg = head(fe_tr_g[idx], fm_tr_g[idx])
            loss = F.binary_cross_entropy_with_logits(lg, y_tr_g[idx] * 0.98 + 0.01)
            loss.backward()
            opt.step()
        sched.step()
        head.eval()
        with torch.no_grad():
            probs = torch.sigmoid(head(fe_va_g, fm_va_g)).cpu().numpy()
        t1 = compute_top1(probs, y_va_np)
        mf1 = compute_macro_f1(probs, y_va_np, 0.4)
        sc = 0.60 * t1 + 0.40 * mf1
        if sc > best_sc:
            best_sc = sc
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        probs = torch.sigmoid(head(fe_va_g, fm_va_g)).cpu().numpy()
    ths = np.clip(calibrate_class_thresholds(probs, y_va_np, grid=np.linspace(0.25, 0.55, 13)), 0.25, 0.55)
    return head, best_state, compute_top1(probs, y_va_np), compute_macro_f1(probs, y_va_np, ths), ths


def main():
    amp_dtype = torch.bfloat16 if (DEVICE == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    snap_dir = find_eat_large_snapshot()
    dt_w, es, ec, eo, ef, ea, ed = load_data_train_strong()
    dt_ev = [[] for _ in range(len(dt_w))]
    for si, c, on, off, az, dist in zip(es, ec, eo, ef, ea, ed):
        dt_ev[int(si)].append((int(c), float(on), float(off), float(az), float(dist)))
    col_w, col_cls = load_collect_train_clean()
    _, _, _, _, _, _, bg_w, bg_l = load_stem_pools()
    val_data = load_val_data_and_zt(bg_w[::5], bg_l[::5])
    val_mono = 0.5 * (val_data["stereo"][:, 0] + val_data["stereo"][:, 1])
    val_y = val_data["y"]

    dt_w_gpu = torch.from_numpy(dt_w).to(DEVICE)
    col_w_gpu = torch.from_numpy(col_w).to(DEVICE)
    syn = OnlineSynth2H(split="train", layout="stereo", device=DEVICE, seed=2026)

    eat_m = train_stage_eat(syn, dt_w_gpu, dt_ev, col_w_gpu, col_cls, val_mono, val_y, snap_dir, amp_dtype)
    mn_m = train_stage_mn40(syn, dt_w_gpu, dt_ev, col_w_gpu, col_cls, val_mono, val_y, amp_dtype)

    # Stage C: Build mixed train feature bank & train compact < 10 MB StrongGatedFusionHead
    print("\n=== Stage C: Training Compact StrongGatedFusionHead + data_val Calibration ===", flush=True)
    rng = np.random.default_rng(777)
    tr_wavs, tr_ys = [], []
    # 3,600 online synth + 6,000 data_train + 3x collect_train clean45
    for _ in range(112):
        sb = syn.sample_batch(32, rng, return_stems=False, include_zt=False)
        tr_wavs.append((0.5 * (sb["x"][:, 0] + sb["x"][:, 1])).cpu())
        tr_ys.append(sb["sed"].max(dim=1).values.cpu())
    for i in range(len(dt_w)):
        evs = dt_ev[i]
        t0 = float(np.clip(min(e[1] for e in evs) - 0.05, 0.0, 0.99))
        s0 = int(round(t0 * SR))
        w = torch.from_numpy(dt_w[i, :, s0:s0 + TARGET_SAMPLES].astype(np.float32))
        tr_wavs.append((0.5 * (w[0] + w[1])).unsqueeze(0))
        y = torch.zeros((1, N_CLASSES))
        for c_i, *_ in evs:
            y[0, int(c_i)] = 1.0
        tr_ys.append(y)
    for _ in range(3):
        for i in range(len(col_w)):
            s0 = int(0.25 * SR)
            tr_wavs.append(torch.from_numpy(col_w[i, s0:s0 + TARGET_SAMPLES].astype(np.float32)).unsqueeze(0))
            y = torch.zeros((1, N_CLASSES))
            y[0, int(col_cls[i])] = 1.0
            tr_ys.append(y)

    tr_mono = torch.cat(tr_wavs, dim=0)
    tr_y_t = torch.cat(tr_ys, dim=0)
    fe_tr, fm_tr = extract_pair_features(eat_m, mn_m, tr_mono, amp_dtype)
    fe_va, fm_va = extract_pair_features(eat_m, mn_m, val_mono, amp_dtype)

    head, head_state, val_t1, val_mf1, ths = train_fusion_head(fe_tr, fm_tr, tr_y_t, fe_va, fm_va, torch.from_numpy(val_y), val_y)
    print(
        f"StrongGatedFusionHead (EAT-large + mn40_as_ext): val_top1={val_t1:.4f}, val_mf1_cal={val_mf1:.4f}",
        flush=True,
    )
    print(f"  thresholds [0.25, 0.55]: { {c: round(float(t), 3) for c, t in zip(CLASSES, ths)} }", flush=True)

    payload = {
        "state": head_state,
        "classes": CLASSES,
        "dim_eat": int(fe_tr.shape[1]),
        "dim_mn40": int(fm_tr.shape[1]),
        "dim_clap": 0,
        "hidden": 320,
        "class_thresholds": {c: float(t) for c, t in zip(CLASSES, ths)},
        "val_metrics": {"val_top1": round(val_t1, 4), "val_mf1_cal": round(val_mf1, 4)},
    }
    out_repo = AN / "halo_analyzer" / "models" / "weights" / "strong_ensemble_ft.pt"
    out_me = ME / "weights" / "heads" / "strong_ensemble_ft.pt"
    out_me.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_repo)
    torch.save(payload, out_me)
    print(f"Saved compact head -> {out_repo} ({out_repo.stat().st_size} B)", flush=True)

    del syn, dt_w_gpu, col_w_gpu, eat_m, mn_m
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
