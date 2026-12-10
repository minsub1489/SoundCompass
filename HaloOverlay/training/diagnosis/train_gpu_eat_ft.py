"""Exp B: End-to-end fine-tuning of EfficientAT mn10 (fixing old finetune collapse).

Fixes applied:
  1. Initialize MLP head from HaloOverlay/training/weights/heads/efficientat_mn10_game.pt.
  2. Freeze ALL BatchNorm2d running stats & affine params (.eval() + requires_grad_(False));
     unfreeze only upper conv stages features[11..16] + head.
  3. Online data augmentation over all 6,000 data_train scenes + balanced oversampled collect_train clean45
     (random start jitter, +/-6 dB random gain, SpecAugment freq/time masking, waveform Mixup alpha=0.4).
  4. Differential LR (backbone 3e-5, head 3e-4), Cosine LR, AMP FP16, grad clip 1.0, EMA,
     checkpoint selected strictly on data_val (0.5*top1 + 0.5*macro_f1).

Saves full checkpoint to: HaloOverlay/training/weights/efficientat_mn10_ft.pt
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

SR = 32000
N_CLASSES = len(CLASSES)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def make_head(dim: int = 960, n_classes: int = N_CLASSES) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Dropout(0.2),
        nn.Linear(dim, 256),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(256, n_classes),
    )


def preload_public_train(resampler_cache: dict[int, AT.Resample]):
    """Preload 1.8 s window around onset at 32 kHz (float16) for fast online jitter/gain/mixup."""
    lab = pd.read_csv(ME / "data_train" / "labels.csv")
    waves, ys = [], []
    win_n = int(1.8 * SR)
    for _, g in lab.groupby("scene", sort=True):
        x, sr = sf.read(str(ME / "data_train" / g["wav"].iloc[0]), dtype="float32", always_2d=True)
        mono = x.mean(axis=1)
        onset = float(g["onset"].min())
        a = max(0, int((onset - 0.45) * sr))
        b = a + int(1.8 * sr)
        seg = mono[a:b]
        t = torch.from_numpy(np.ascontiguousarray(seg))
        if sr != SR:
            res = resampler_cache.get(sr)
            if res is None:
                res = AT.Resample(sr, SR)
                resampler_cache[sr] = res
            t = res(t)
        if t.shape[0] < win_n:
            t = F.pad(t, (0, win_n - t.shape[0]))
        else:
            t = t[:win_n]
        y = np.zeros(N_CLASSES, dtype=np.float32)
        for c in g["cls"]:
            y[CLASSES.index(c)] = 1.0
        waves.append(t.half().numpy())
        ys.append(y)
    # onset is at ~0.45s inside each 1.8s buffer; 1.0s crop starts at 0.40s + jitter[-0.30, +0.30]
    return np.stack(waves), np.stack(ys)


def preload_collect_train(resampler_cache: dict[int, AT.Resample]):
    d = pd.read_csv(ME / "diagnosis" / "surround71" / "collect_train" / "labels.csv")
    d = d[d.clean45 & ~d.file.astype(str).str.startswith("halomix_")].reset_index(drop=True)
    waves, ys = [], []
    win_n = int(1.8 * SR)
    base = ME / "diagnosis" / "surround71" / "collect_train" / "clips"
    for r in d.itertuples():
        x, sr = sf.read(str(base / r.file), dtype="float32", always_2d=True)
        t = torch.from_numpy(np.ascontiguousarray(x.mean(axis=1)))
        if sr != SR:
            res = resampler_cache.get(sr)
            if res is None:
                res = AT.Resample(sr, SR)
                resampler_cache[sr] = res
            t = res(t)
        if t.shape[0] < win_n:
            t = F.pad(t, (0, win_n - t.shape[0]))
        else:
            t = t[:win_n]
        y = np.zeros(N_CLASSES, dtype=np.float32)
        y[CLASSES.index(r.cls)] = 1.0
        waves.append(t.half().numpy())
        ys.append(y)
    # clip onset is around 0.30s -> nominal crop starts at 0.25s + jitter[-0.20, +0.35]
    return np.stack(waves), np.stack(ys)


def load_val_mels(mel_fn: AugmentMelSTFT, resampler_cache: dict[int, AT.Resample]):
    lab = pd.read_csv(ME / "data_val" / "labels.csv")
    mels, ys = [], []
    with torch.no_grad():
        batch_w = []
        for _, g in lab.groupby("scene", sort=True):
            x, sr = sf.read(str(ME / "data_val" / g["wav"].iloc[0]), dtype="float32", always_2d=True)
            a = max(0, int((float(g["onset"].min()) - 0.05) * sr))
            piece = x[a:a + sr].mean(axis=1)
            t = torch.from_numpy(np.ascontiguousarray(piece))
            if sr != SR:
                res = resampler_cache.get(sr)
                if res is None:
                    res = AT.Resample(sr, SR)
                    resampler_cache[sr] = res
                t = res(t)
            t = F.pad(t, (0, max(0, 10 * SR - t.shape[0])))[:10 * SR]
            batch_w.append(t)
            y = np.zeros(N_CLASSES, dtype=np.float32)
            for c in g["cls"]:
                y[CLASSES.index(c)] = 1.0
            ys.append(y)
            if len(batch_w) == 64:
                mels.append(mel_fn(torch.stack(batch_w).to(DEVICE)).unsqueeze(1).cpu())
                batch_w.clear()
        if batch_w:
            mels.append(mel_fn(torch.stack(batch_w).to(DEVICE)).unsqueeze(1).cpu())
    return torch.cat(mels, dim=0), np.stack(ys)


def spec_augment(mel: torch.Tensor, freq_mask: int = 16, time_mask: int = 12) -> torch.Tensor:
    """mel: (B, 1, F, T) — apply light SpecAugment over active 1s frames (first ~105 frames)."""
    out = mel.clone()
    B, _, F_bins, T_frames = out.shape
    t_lim = min(110, T_frames)
    for b in range(B):
        f = int(torch.randint(0, freq_mask + 1, (1,)).item())
        if f > 0:
            f0 = int(torch.randint(0, max(1, F_bins - f), (1,)).item())
            out[b, :, f0:f0 + f, :] = 0.0
        t = int(torch.randint(0, time_mask + 1, (1,)).item())
        if t > 0:
            t0 = int(torch.randint(0, max(1, t_lim - t), (1,)).item())
            out[b, :, :, t0:t0 + t] = 0.0
    return out


def set_backbone_train_frozen_bn(model: nn.Module, train: bool) -> None:
    model.train(train)
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


class EATEvalAdapter:
    def __init__(self, model: nn.Module, mel: AugmentMelSTFT, head: nn.Module, device: str):
        self.model = model.eval()
        self.mel = mel.eval()
        self.head = head.eval()
        self.device = torch.device(device)
        self._res: dict[int, AT.Resample] = {}

    @torch.no_grad()
    def predict_probs_batch(self, audios: list[np.ndarray], sr: int) -> np.ndarray:
        tensors = []
        for a in audios:
            arr = np.asarray(a, np.float32)
            if arr.ndim == 2:
                arr = arr.mean(axis=1)
            t = torch.from_numpy(np.ascontiguousarray(arr))[None].to(self.device)
            if sr != SR:
                r = self._res.get(sr)
                if r is None:
                    r = AT.Resample(sr, SR).to(self.device)
                    self._res[sr] = r
                t = r(t)
            tensors.append(F.pad(t, (0, max(0, 10 * SR - t.shape[-1]))))
        batch = torch.cat(tensors, dim=0)
        mel = self.mel(batch).unsqueeze(1)
        with torch.autocast("cuda", enabled=(self.device.type == "cuda")):
            _, feat = self.model(mel)
        return torch.sigmoid(self.head(feat.float())).cpu().numpy()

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


def main():
    res_cpu: dict[int, AT.Resample] = {}
    print("Preloading data_train (6,000) and collect_train clean45 (537)...", flush=True)
    pub_w, pub_y = preload_public_train(res_cpu)
    col_w, col_y = preload_collect_train(res_cpu)

    mel_fn = AugmentMelSTFT(n_mels=128, sr=SR, win_length=800, hopsize=320).to(DEVICE).eval().requires_grad_(False)
    val_mels, y_va = load_val_mels(mel_fn, res_cpu)

    # Init backbone + pre-trained game head
    model = get_model(width_mult=1.0, pretrained_name="mn10_as").to(DEVICE)
    ck_game = torch.load(ME / "weights" / "heads" / "efficientat_mn10_game.pt", map_location="cpu", weights_only=True)
    head = make_head(ck_game["dim"], len(CLASSES)).to(DEVICE)
    head.load_state_dict(ck_game["state"])

    # Freeze all BN + early stages features[0..10]; unfreeze conv/linear inside features[11..16]
    model.requires_grad_(False)
    bb_params = []
    for stage_idx in range(11, len(model.features)):
        for m in model.features[stage_idx].modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
                m.requires_grad_(False)
            elif len(list(m.children())) == 0:
                for p in m.parameters(recurse=False):
                    p.requires_grad_(True)
                    bb_params.append(p)

    print(f"Unfrozen backbone params (features[11..16] non-BN): {sum(p.numel() for p in bb_params):,}", flush=True)

    # Oversample collect_train clean45 6x per epoch -> 3,222 game + 6,000 public = 9,222
    col_repeat = 6
    n_pub = len(pub_w)
    n_col = len(col_w) * col_repeat
    total_tr = n_pub + n_col
    y_all = np.concatenate([pub_y, np.tile(col_y, (col_repeat, 1))], axis=0)
    pos = torch.tensor(y_all.mean(0), device=DEVICE)
    pos_weight = ((1.0 - pos) / pos.clamp(min=1e-3)).sqrt()

    epochs = 15
    batch_size = 64
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": 3e-5, "weight_decay": 1e-2},
        {"params": head.parameters(), "lr": 3e-4, "weight_decay": 1e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))

    ema_model = copy.deepcopy(model).eval().requires_grad_(False)
    ema_head = copy.deepcopy(head).eval().requires_grad_(False)

    rng = np.random.default_rng(42)
    best_score, best_ep, best_payload = -1.0, -1, None
    pad_10s = 10 * SR

    for ep in range(epochs):
        set_backbone_train_frozen_bn(model, True)
        head.train()
        order = rng.permutation(total_tr)
        for i in range(0, total_tr, batch_size):
            b_ids = order[i:i + batch_size]
            crops, yb_list = [], []
            for idx in b_ids:
                if idx < n_pub:
                    w = pub_w[idx].astype(np.float32)
                    base_s = 0.40 + float(rng.uniform(-0.30, 0.30))
                    y = pub_y[idx]
                else:
                    ci = (idx - n_pub) % len(col_w)
                    w = col_w[ci].astype(np.float32)
                    base_s = 0.25 + float(rng.uniform(-0.20, 0.35))
                    y = col_y[ci]
                a0 = max(0, min(len(w) - SR, int(round(base_s * SR))))
                gain = float(10.0 ** (rng.uniform(-6.0, 6.0) / 20.0))
                crops.append(w[a0:a0 + SR] * gain)
                yb_list.append(y)
            xb_w = torch.from_numpy(np.stack(crops)).to(DEVICE)
            yb = torch.from_numpy(np.stack(yb_list)).to(DEVICE)
            if rng.random() < 0.5:
                lam = float(rng.beta(0.4, 0.4))
                perm2 = torch.randperm(len(xb_w), device=DEVICE)
                xb_w = lam * xb_w + (1.0 - lam) * xb_w[perm2]
                yb = torch.maximum(yb, yb[perm2])
            xb_10s = F.pad(xb_w, (0, pad_10s - SR))
            with torch.no_grad():
                mel = mel_fn(xb_10s).unsqueeze(1)
                if rng.random() < 0.5:
                    mel = spec_augment(mel)

            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                _, feat = model(mel)
                logits = head(feat.float())
                y_s = yb * 0.98 + 0.01
                bce = F.binary_cross_entropy_with_logits(logits, y_s, pos_weight=pos_weight, reduction="none")
                pr = torch.sigmoid(logits)
                pt = pr * yb + (1.0 - pr) * (1.0 - yb)
                loss = (0.5 * bce + 0.5 * ((1.0 - pt).clamp(min=1e-4) ** 1.5) * bce).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(bb_params + list(head.parameters()), 1.0)
            scaler.step(opt)
            scaler.update()

            with torch.no_grad():
                for pe, pn in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(0.995).add_(pn, alpha=0.005)
                for pe, pn in zip(ema_head.parameters(), head.parameters()):
                    pe.mul_(0.995).add_(pn, alpha=0.005)
        sched.step()

        ema_model.eval()
        ema_head.eval()
        p_va = []
        with torch.no_grad():
            for i in range(0, len(val_mels), 64):
                with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                    _, feat = ema_model(val_mels[i:i + 64].to(DEVICE))
                p_va.append(torch.sigmoid(ema_head(feat.float())).cpu().numpy())
        p_va_np = np.concatenate(p_va, axis=0)
        t1 = compute_top1(p_va_np, y_va)
        mf1 = compute_macro_f1(p_va_np, y_va)
        sc = 0.5 * t1 + 0.5 * mf1
        print(f"epoch {ep+1:2d}/{epochs}: val_top1={t1:.4f} val_mf1={mf1:.4f} score={sc:.4f}", flush=True)
        if sc > best_score:
            best_score, best_ep = sc, ep
            best_payload = {
                "backbone_state": {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()},
                "head_state": {k: v.detach().cpu().clone() for k, v in ema_head.state_dict().items()},
                "dim": 960,
                "classes": CLASSES,
                "epoch": ep,
                "val_top1": t1,
                "val_macro_f1": mf1,
            }

    out_path = ME / "weights" / "efficientat_mn10_ft.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_payload, out_path)
    print(f"Saved best (ep={best_ep+1}): {out_path} ({out_path.stat().st_size} B)", flush=True)

    model.load_state_dict(best_payload["backbone_state"])
    head.load_state_dict(best_payload["head_state"])
    datasets = load_all_eval_datasets()
    ad = EATEvalAdapter(model, mel_fn, head, DEVICE)
    row, row_cal = evaluate_adapter("efficientat_mn10_ft", ad, datasets, return_both=True)
    print(format_summary_row(row), flush=True)
    print(format_summary_row(row_cal), flush=True)
    print(f"  per-class collect_test 1.0s: { {k: round(v, 3) for k, v in row['collect_per_class_1s'].items()} }", flush=True)
    (ME / "diagnosis" / "gpu_exp_b_eat_ft.json").write_text(json.dumps([row, row_cal], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
