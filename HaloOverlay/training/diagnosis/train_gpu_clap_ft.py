"""Exp C: Upper-stage fine-tuning of LAION CLAP larger_general audio encoder (HTSAT layers[2:]).

Uses GPU Torch STFT + slaney mel filters matching ClapProcessor to avoid CPU STFT bottlenecks.
Unfreezes ONLY audio_model.audio_encoder.layers[2:], norm, audio_projection, and head
(initialized from clap_general_game.pt). All BatchNorm and lower stages stay frozen in eval().
Trained strictly on data_train (6,000) + collect_train clean45 (6x oversampled, no halomix_).
Checkpointed strictly on data_val (0.5*top1 + 0.5*macro_f1).

Saves: HaloOverlay/training/weights/clap_general_ft.pt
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
from halo_analyzer.models.head_clap_general_game import _load_clap, head_model  # noqa: E402

SR = 48000
MAX_SAMPLES = 480000
N_CLASSES = len(CLASSES)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class ClapGpuFrontend(nn.Module):
    """Exact GPU equivalent of ClapProcessor(padding='repeatpad', sampling_rate=48000)."""

    def __init__(self, mel_filters_slaney: np.ndarray):
        super().__init__()
        self.register_buffer("window", torch.hann_window(1024, periodic=False))
        self.register_buffer("melW", torch.from_numpy(np.ascontiguousarray(mel_filters_slaney, dtype=np.float32)))

    def forward(self, wavs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """wavs: (B, L) at 48 kHz -> input_features (B, 1, 1001, 64), is_longer (B, 1)."""
        b, n = wavs.shape
        is_longer = torch.full((b, 1), n > MAX_SAMPLES, dtype=torch.bool, device=wavs.device)
        if n < MAX_SAMPLES:
            reps = (MAX_SAMPLES + n - 1) // n
            x10 = wavs.repeat(1, reps)[:, :MAX_SAMPLES]
        else:
            x10 = wavs[:, :MAX_SAMPLES]
        spec = torch.stft(
            x10, n_fft=1024, hop_length=480, win_length=1024,
            window=self.window, center=True, pad_mode="reflect", return_complex=True,
        )
        power = spec.real ** 2 + spec.imag ** 2  # (B, 513, 1001)
        mel = torch.matmul(power.transpose(1, 2), self.melW)  # (B, 1001, 64)
        db = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
        return db.unsqueeze(1), is_longer


def preload_48k_split(split: str):
    lab = pd.read_csv(ME / split / "labels.csv")
    waves, ys = [], []
    win_n = int(1.8 * SR)
    res_cache: dict[int, AT.Resample] = {}
    for _, g in lab.groupby("scene", sort=True):
        x, sr = sf.read(str(ME / split / g["wav"].iloc[0]), dtype="float32", always_2d=True)
        mono = x.mean(axis=1)
        onset = float(g["onset"].min())
        a = max(0, int((onset - 0.45) * sr))
        seg = mono[a:a + int(1.8 * sr)]
        t = torch.from_numpy(np.ascontiguousarray(seg))
        if sr != SR:
            r = res_cache.setdefault(sr, AT.Resample(sr, SR))
            t = r(t)
        if t.shape[0] < win_n:
            t = F.pad(t, (0, win_n - t.shape[0]))
        else:
            t = t[:win_n]
        y = np.zeros(N_CLASSES, dtype=np.float32)
        for c in g["cls"]:
            y[CLASSES.index(c)] = 1.0
        waves.append(t.half().numpy())
        ys.append(y)
    return np.stack(waves), np.stack(ys)


def preload_48k_collect_train():
    d = pd.read_csv(ME / "diagnosis" / "surround71" / "collect_train" / "labels.csv")
    d = d[d.clean45 & ~d.file.astype(str).str.startswith("halomix_")].reset_index(drop=True)
    waves, ys = [], []
    win_n = int(1.8 * SR)
    base = ME / "diagnosis" / "surround71" / "collect_train" / "clips"
    res_cache: dict[int, AT.Resample] = {}
    for r in d.itertuples():
        x, sr = sf.read(str(base / r.file), dtype="float32", always_2d=True)
        t = torch.from_numpy(np.ascontiguousarray(x.mean(axis=1)))
        if sr != SR:
            t = res_cache.setdefault(sr, AT.Resample(sr, SR))(t)
        if t.shape[0] < win_n:
            t = F.pad(t, (0, win_n - t.shape[0]))
        else:
            t = t[:win_n]
        y = np.zeros(N_CLASSES, dtype=np.float32)
        y[CLASSES.index(r.cls)] = 1.0
        waves.append(t.half().numpy())
        ys.append(y)
    return np.stack(waves), np.stack(ys)


def load_48k_val_features(frontend: ClapGpuFrontend):
    lab = pd.read_csv(ME / "data_val" / "labels.csv")
    feats, is_longers, ys = [], [], []
    res_cache: dict[int, AT.Resample] = {}
    batch_w = []
    with torch.no_grad():
        for _, g in lab.groupby("scene", sort=True):
            x, sr = sf.read(str(ME / "data_val" / g["wav"].iloc[0]), dtype="float32", always_2d=True)
            a = max(0, int((float(g["onset"].min()) - 0.05) * sr))
            piece = x[a:a + sr].mean(axis=1)
            t = torch.from_numpy(np.ascontiguousarray(piece))
            if sr != SR:
                t = res_cache.setdefault(sr, AT.Resample(sr, SR))(t)
            if t.shape[0] < SR:
                t = F.pad(t, (0, SR - t.shape[0]))
            else:
                t = t[:SR]
            batch_w.append(t)
            y = np.zeros(N_CLASSES, dtype=np.float32)
            for c in g["cls"]:
                y[CLASSES.index(c)] = 1.0
            ys.append(y)
            if len(batch_w) == 32:
                f, il = frontend(torch.stack(batch_w).to(DEVICE))
                feats.append(f.half().cpu())
                is_longers.append(il.cpu())
                batch_w.clear()
        if batch_w:
            f, il = frontend(torch.stack(batch_w).to(DEVICE))
            feats.append(f.half().cpu())
            is_longers.append(il.cpu())
    return torch.cat(feats, dim=0), torch.cat(is_longers, dim=0), np.stack(ys)


def spec_augment_clap(feat: torch.Tensor, freq_mask: int = 8, time_mask: int = 40) -> torch.Tensor:
    out = feat.clone()
    B, _, T, F_bins = out.shape
    for b in range(B):
        f = int(torch.randint(0, freq_mask + 1, (1,)).item())
        if f > 0:
            f0 = int(torch.randint(0, max(1, F_bins - f), (1,)).item())
            out[b, :, :, f0:f0 + f] = out[b].mean()
        t = int(torch.randint(0, time_mask + 1, (1,)).item())
        if t > 0:
            t0 = int(torch.randint(0, max(1, T - t), (1,)).item())
            out[b, :, t0:t0 + t, :] = out[b].mean()
    return out


def set_clap_train_mode(clap: nn.Module) -> None:
    clap.eval()
    clap.audio_model.audio_encoder.layers[2].train()
    clap.audio_model.audio_encoder.layers[3].train()
    clap.audio_model.audio_encoder.norm.train()
    clap.audio_projection.train()
    for m in clap.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


class ClapEvalAdapter:
    def __init__(self, clap: nn.Module, frontend: ClapGpuFrontend, head: nn.Module, device: str):
        self.clap = clap.eval()
        self.frontend = frontend.eval()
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
            t = torch.from_numpy(np.ascontiguousarray(arr)).to(self.device)
            if sr != SR:
                r = self._res.get(sr)
                if r is None:
                    r = AT.Resample(sr, SR).to(self.device)
                    self._res[sr] = r
                t = r(t)
            tensors.append(t)
        # Pad in batch if lengths differ slightly
        max_len = max(t.shape[0] for t in tensors)
        wavs = torch.stack([F.pad(t, (0, max_len - t.shape[0])) for t in tensors], dim=0)
        feat, il = self.frontend(wavs)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(self.device.type == "cuda")):
            out = self.clap.get_audio_features(input_features=feat, is_longer=il)
            emb = F.normalize(out if torch.is_tensor(out) else out.pooler_output, dim=-1)
        return torch.sigmoid(self.head(emb.float())).cpu().numpy()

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
    from transformers import ClapModel, ClapProcessor

    proc, clap = _load_clap(ClapModel, ClapProcessor)
    clap = clap.to(DEVICE)
    frontend = ClapGpuFrontend(proc.feature_extractor.mel_filters_slaney).to(DEVICE).eval().requires_grad_(False)

    ck_game = torch.load(ME / "weights" / "heads" / "clap_general_game.pt", map_location="cpu", weights_only=True)
    head = head_model(ck_game["dim"], len(CLASSES)).to(DEVICE)
    head.load_state_dict(ck_game["state"])

    print("Preloading 48 kHz data_train (6,000) and collect_train clean45 (537)...", flush=True)
    pub_w, pub_y = preload_48k_split("data_train")
    col_w, col_y = preload_48k_collect_train()
    val_feats, val_il, y_va = load_48k_val_features(frontend)

    # Freeze entire CLAP, then unfreeze audio_encoder.layers[2:], norm, audio_projection
    clap.requires_grad_(False)
    enc_params = []
    for mod in (
        clap.audio_model.audio_encoder.layers[2],
        clap.audio_model.audio_encoder.layers[3],
        clap.audio_model.audio_encoder.norm,
        clap.audio_projection,
    ):
        for p in mod.parameters():
            p.requires_grad_(True)
            enc_params.append(p)

    print(f"Unfrozen CLAP params (layers[2:] + norm + proj): {sum(p.numel() for p in enc_params):,}", flush=True)

    col_repeat = 6
    n_pub = len(pub_w)
    n_col = len(col_w) * col_repeat
    total_tr = n_pub + n_col
    y_all = np.concatenate([pub_y, np.tile(col_y, (col_repeat, 1))], axis=0)
    pos = torch.tensor(y_all.mean(0), device=DEVICE)
    pos_weight = ((1.0 - pos) / pos.clamp(min=1e-3)).sqrt()

    epochs = 10
    batch_size = 32
    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": 2e-5, "weight_decay": 1e-2},
        {"params": head.parameters(), "lr": 2e-4, "weight_decay": 1e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # EMA ONLY over trainable sub-modules to save VRAM/time
    trainable_mods = nn.ModuleList([
        clap.audio_model.audio_encoder.layers[2],
        clap.audio_model.audio_encoder.layers[3],
        clap.audio_model.audio_encoder.norm,
        clap.audio_projection,
        head,
    ])
    ema_state = {k: v.detach().clone() for k, v in trainable_mods.state_dict().items()}

    rng = np.random.default_rng(42)
    best_score, best_ep, best_state = -1.0, -1, None
    amp_dtype = torch.bfloat16 if (DEVICE == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    for ep in range(epochs):
        set_clap_train_mode(clap)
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
            with torch.no_grad():
                feat, il = frontend(xb_w)
                if rng.random() < 0.4:
                    feat = spec_augment_clap(feat)

            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
                out = clap.get_audio_features(input_features=feat, is_longer=il)
                emb = F.normalize(out if torch.is_tensor(out) else out.pooler_output, dim=-1)
                logits = head(emb.float())
                y_s = yb * 0.98 + 0.01
                bce = F.binary_cross_entropy_with_logits(logits, y_s, pos_weight=pos_weight, reduction="none")
                pr = torch.sigmoid(logits)
                pt = pr * yb + (1.0 - pr) * (1.0 - yb)
                loss = (0.5 * bce + 0.5 * ((1.0 - pt).clamp(min=1e-4) ** 1.5) * bce).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc_params + list(head.parameters()), 1.0)
            opt.step()

            with torch.no_grad():
                cur = trainable_mods.state_dict()
                for k in ema_state:
                    if ema_state[k].is_floating_point():
                        ema_state[k].mul_(0.995).add_(cur[k], alpha=0.005)
                    else:
                        ema_state[k].copy_(cur[k])
        sched.step()

        # Swap in EMA weights temporarily for validation
        live_state = {k: v.detach().clone() for k, v in trainable_mods.state_dict().items()}
        trainable_mods.load_state_dict(ema_state)
        clap.eval()
        head.eval()
        p_va = []
        with torch.no_grad():
            for i in range(0, len(val_feats), 64):
                vf = val_feats[i:i + 64].to(device=DEVICE, dtype=torch.float32)
                vi = val_il[i:i + 64].to(DEVICE)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
                    out = clap.get_audio_features(input_features=vf, is_longer=vi)
                    emb = F.normalize(out if torch.is_tensor(out) else out.pooler_output, dim=-1)
                p_va.append(torch.sigmoid(head(emb.float())).cpu().numpy())
        p_va_np = np.concatenate(p_va, axis=0)
        t1 = compute_top1(p_va_np, y_va)
        mf1 = compute_macro_f1(p_va_np, y_va)
        sc = 0.5 * t1 + 0.5 * mf1
        print(f"epoch {ep+1:2d}/{epochs}: val_top1={t1:.4f} val_mf1={mf1:.4f} score={sc:.4f}", flush=True)
        if sc > best_score:
            best_score, best_ep = sc, ep
            best_state = {k: v.detach().cpu().clone() for k, v in ema_state.items()}
        trainable_mods.load_state_dict(live_state)

    trainable_mods.load_state_dict(best_state)
    clap.eval()
    head.eval()
    payload = {
        "trainable_state": best_state,
        "dim": 512,
        "classes": CLASSES,
        "epoch": best_ep,
        "val_score": best_score,
    }
    out_path = ME / "weights" / "clap_general_ft.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    print(f"Saved best (ep={best_ep+1}): {out_path} ({out_path.stat().st_size} B)", flush=True)

    datasets = load_all_eval_datasets()
    ad = ClapEvalAdapter(clap, frontend, head, DEVICE)
    row, row_cal = evaluate_adapter("clap_general_ft", ad, datasets, return_both=True)
    print(format_summary_row(row), flush=True)
    print(format_summary_row(row_cal), flush=True)
    print(f"  per-class collect_test 1.0s: { {k: round(v, 3) for k, v in row['collect_per_class_1s'].items()} }", flush=True)
    (ME / "diagnosis" / "gpu_exp_c_clap_ft.json").write_text(json.dumps([row, row_cal], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
