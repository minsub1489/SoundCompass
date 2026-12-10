"""Stage 2: Train Stereo-Aware Lightweight SuDoRM-RF 3-Stem Separator (32 kHz).

STRICT ZERO LEAKAGE:
  - Trains ONLY on HaloOverlay/training/train_sfx/manifest.csv where split == 'train' + esc50_bg noise.
  - Selects checkpoints ONLY on held-out split == 'val' mixtures (4 categories: 2-src same-dir,
    2-src diff-dir, 3-src, and 1-src clean passthrough).
  - NEVER touches split == 'test', data_test2_*, collect_test, or collect_map.

Saves:
  HaloOverlay/training/weights/neural_sep_3stem.pt
  HaloOverlay/analyzer/halo_analyzer/models/weights/neural_sep_3stem.pt (< 10 MB)
"""
import itertools
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF

ROOT = Path(__file__).resolve().parents[3]
ME = ROOT / "HaloOverlay" / "training"
AN = ROOT / "HaloOverlay" / "analyzer"
sys.path.insert(0, str(AN))

from halo_analyzer.models.neural_separator import SR, TARGET_SAMPLES, SuDoRMRF3Stem  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE_DIR = ME / "diagnosis" / "game_feats"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SFX_DIR = ME / "train_sfx"
PERMS_3 = list(itertools.permutations(range(3)))


def _read_active_32k(path: Path, max_s: float = 2.0) -> np.ndarray | None:
    try:
        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception:
        return None
    mono = x.mean(axis=1)
    if len(mono) < int(0.15 * sr):
        return None
    if sr != SR:
        t = AF.resample(torch.from_numpy(np.ascontiguousarray(mono)), sr, SR).numpy()
    else:
        t = mono
    # Trim leading/trailing near-silence so 1.0 s crops contain real audio events
    peak = float(np.max(np.abs(t)))
    if peak < 1e-4:
        return None
    idx = np.where(np.abs(t) > 0.03 * peak)[0]
    if len(idx) > 0:
        a = max(0, int(idx[0]) - int(0.05 * SR))
        t = t[a:]
    max_n = int(max_s * SR)
    if len(t) > max_n:
        t = t[:max_n]
    t = t / (float(np.sqrt(np.mean(t ** 2))) + 1e-6) * 0.1
    return t.astype(np.float16)


def load_stem_pools():
    cache = CACHE_DIR / "train_sfx_32k_pools_v1.npz"
    if cache.exists():
        z = np.load(cache)
        return (
            z["tr_wavs"], z["tr_lens"], z["tr_cls"],
            z["va_wavs"], z["va_lens"], z["va_cls"],
            z["bg_wavs"], z["bg_lens"],
        )

    df = pd.read_csv(SFX_DIR / "manifest.csv")
    df_tr = df[df["split"] == "train"].reset_index(drop=True)
    df_va = df[df["split"] == "val"].reset_index(drop=True)
    bg_files = sorted(p for p in (SFX_DIR / "esc50_bg").rglob("*") if p.is_file() and p.suffix.lower() in {".wav", ".flac", ".ogg"})

    print(f"Preloading train_sfx (train={len(df_tr)}, val={len(df_va)}, esc50_bg={len(bg_files)})...", flush=True)

    def load_list(paths, cls_list=None):
        wavs, lens, clss = [], [], []
        with ThreadPoolExecutor(max_workers=8) as ex:
            res = list(ex.map(_read_active_32k, paths))
        max_n = 2 * SR
        for i, w in enumerate(res):
            if w is None or len(w) < int(0.15 * SR):
                continue
            buf = np.zeros(max_n, dtype=np.float16)
            buf[:len(w)] = w
            wavs.append(buf)
            lens.append(len(w))
            if cls_list is not None:
                clss.append(cls_list[i])
        return np.stack(wavs), np.array(lens, dtype=np.int32), (np.array(clss) if cls_list is not None else None)

    tr_w, tr_l, tr_c = load_list([SFX_DIR / f for f in df_tr["file"]], df_tr["cls"].tolist())
    va_w, va_l, va_c = load_list([SFX_DIR / f for f in df_va["file"]], df_va["cls"].tolist())
    bg_w, bg_l, _ = load_list(bg_files, None)
    np.savez(cache, tr_wavs=tr_w, tr_lens=tr_l, tr_cls=tr_c, va_wavs=va_w, va_lens=va_l, va_cls=va_c, bg_wavs=bg_w, bg_lens=bg_l)
    return tr_w, tr_l, tr_c, va_w, va_l, va_c, bg_w, bg_l


def _crop_1s(wav_buf: np.ndarray, valid_len: int, rng: np.random.Generator) -> np.ndarray:
    w = wav_buf[:valid_len].astype(np.float32)
    if valid_len >= TARGET_SAMPLES:
        s0 = int(rng.integers(0, valid_len - TARGET_SAMPLES + 1))
        return w[s0:s0 + TARGET_SAMPLES]
    out = np.zeros(TARGET_SAMPLES, dtype=np.float32)
    off = int(rng.integers(0, max(1, TARGET_SAMPLES - valid_len + 1))) if valid_len < TARGET_SAMPLES // 2 else 0
    out[off:off + valid_len] = w
    return out


_IDX_32K = np.arange(TARGET_SAMPLES, dtype=np.float32)


def _pan_and_itd(mono: np.ndarray, az_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Return stereo (L, R) with constant-power pan and fractional Woodworth ITD at 32 kHz."""
    az = float(np.clip(az_deg, -90.0, 90.0))
    theta = np.radians(az + 90.0) * 0.5
    gl, gr = float(np.cos(theta)), float(np.sin(theta))
    tau = 0.0875 / 343.0 * (np.radians(az) + np.sin(np.radians(az)))
    delay = tau * SR  # + means right leads left -> delay left
    idx = _IDX_32K[:len(mono)]

    def shift(sig: np.ndarray, d: float) -> np.ndarray:
        if d <= 1e-4:
            return sig
        pos = np.clip(idx - d, 0.0, len(sig) - 1.0001)
        i0 = pos.astype(np.int32)
        frac = pos - i0
        return sig[i0] * (1.0 - frac) + sig[i0 + 1] * frac

    left = shift(mono, max(0.0, delay)) * gl
    right = shift(mono, max(0.0, -delay)) * gr
    return left.astype(np.float32), right.astype(np.float32)


def sample_mixture(wavs, lens, clss, bg_wavs, bg_lens, rng: np.random.Generator,
                   force_type: str | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Generate (stereo (2, 32000), targets (3, 32000), M active sources)."""
    if force_type is None:
        r = rng.random()
        mix_type = "1src" if r < 0.20 else ("2src_same" if r < 0.40 else ("2src_diff" if r < 0.70 else "3src"))
    else:
        mix_type = force_type

    n_src = 1 if mix_type == "1src" else (2 if mix_type.startswith("2src") else 3)
    idxs = rng.choice(len(wavs), size=n_src, replace=False)
    while n_src > 1 and len({clss[k] for k in idxs}) < n_src:
        idxs = rng.choice(len(wavs), size=n_src, replace=False)

    if mix_type == "1src":
        azs = [float(rng.uniform(-90.0, 90.0))]
    elif mix_type == "2src_same":
        base_az = float(rng.uniform(-80.0, 80.0))
        azs = [base_az, float(np.clip(base_az + rng.uniform(-10.0, 10.0), -90.0, 90.0))]
    elif mix_type == "2src_diff":
        a1 = float(rng.uniform(-90.0, 90.0))
        a2 = float(rng.uniform(-90.0, 90.0))
        while abs(a2 - a1) < 25.0:
            a2 = float(rng.uniform(-90.0, 90.0))
        azs = [a1, a2]
    else:
        azs = [float(rng.uniform(-90.0, 90.0)) for _ in range(3)]

    mix_l = np.zeros(TARGET_SAMPLES, dtype=np.float32)
    mix_r = np.zeros(TARGET_SAMPLES, dtype=np.float32)
    targets = np.zeros((3, TARGET_SAMPLES), dtype=np.float32)

    for k, (idx, az) in enumerate(zip(idxs, azs)):
        stem = _crop_1s(wavs[idx], int(lens[idx]), rng)
        gain_db = 0.0 if k == 0 else float(rng.uniform(-12.0, 12.0))
        stem = stem * float(10.0 ** (gain_db / 20.0))
        # Mild low-pass occlusion augmentation (30% chance on training mixes)
        if force_type is None and rng.random() < 0.25:
            alpha = float(rng.uniform(0.25, 0.55))
            stem = signal.lfilter([alpha], [1.0, -(1.0 - alpha)], stem).astype(np.float32)
        sl, sr_ch = _pan_and_itd(stem, az)
        mix_l += sl
        mix_r += sr_ch
        targets[k] = 0.5 * (sl + sr_ch)

    # Optional esc50 background noise (higher chance in training; clean in val passthrough test)
    add_bg = (force_type is None and rng.random() < 0.35 and len(bg_wavs) > 0)
    if add_bg:
        bi = int(rng.integers(0, len(bg_wavs)))
        bg = _crop_1s(bg_wavs[bi], int(bg_lens[bi]), rng)
        bg_l, bg_r = _pan_and_itd(bg, float(rng.uniform(-90.0, 90.0)))
        sig_rms = float(np.sqrt(np.mean((0.5 * (mix_l + mix_r)) ** 2)) + 1e-8)
        bg_rms = float(np.sqrt(np.mean((0.5 * (bg_l + bg_r)) ** 2)) + 1e-8)
        snr = float(rng.uniform(4.0, 20.0))
        scale = sig_rms / (bg_rms * (10.0 ** (snr / 20.0)))
        mix_l += bg_l * scale
        mix_r += bg_r * scale

    master = float(10.0 ** (rng.uniform(-6.0, 6.0) / 20.0)) if force_type is None else 1.0
    stereo = np.stack([mix_l, mix_r], axis=0) * master
    targets *= master
    return stereo.astype(np.float32), targets.astype(np.float32), n_src


def make_val_suite(va_w, va_l, va_c, bg_w, bg_l) -> dict:
    rng = np.random.default_rng(2025)
    suite = {}
    for mtype, n_items in (("2src_same", 100), ("2src_diff", 100), ("3src", 100), ("1src", 100)):
        sts, tgts, ms = [], [], []
        for _ in range(n_items):
            s, t, m = sample_mixture(va_w, va_l, va_c, bg_w, bg_l, rng, force_type=mtype)
            sts.append(s)
            tgts.append(t)
            ms.append(m)
        suite[mtype] = (torch.tensor(np.stack(sts)), torch.tensor(np.stack(tgts)), ms[0])
    return suite


def si_sdr(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8, soft_tau: float = 1e-3) -> torch.Tensor:
    """Stabilized SI-SDR in dB (capped smoothly at ~30 dB via soft_tau to prevent 0/0 NaNs)."""
    est_zm = est - est.mean(dim=-1, keepdim=True)
    ref_zm = ref - ref.mean(dim=-1, keepdim=True)
    ref_energy = (ref_zm ** 2).sum(dim=-1, keepdim=True).clamp(min=eps)
    dot = (est_zm * ref_zm).sum(dim=-1, keepdim=True)
    proj = dot / ref_energy * ref_zm
    noise = est_zm - proj
    num = (proj ** 2).sum(dim=-1) + soft_tau * ref_energy.squeeze(-1)
    den = (noise ** 2).sum(dim=-1) + soft_tau * ref_energy.squeeze(-1)
    return 10.0 * torch.log10((num + eps) / (den + eps))


_HANN_WINDOWS: dict[tuple[int, str], torch.Tensor] = {}


def mr_stft_mag_l1(est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Multi-resolution STFT magnitude L1 loss using eps-safe sqrt (avoids complex abs 0/0 NaN)."""
    loss = 0.0
    dev_key = str(est.device)
    for n_fft, hop in ((256, 64), (512, 128), (1024, 256)):
        w = _HANN_WINDOWS.get((n_fft, dev_key))
        if w is None:
            w = torch.hann_window(n_fft, device=est.device)
            _HANN_WINDOWS[(n_fft, dev_key)] = w
        ze = torch.stft(est, n_fft, hop, n_fft, w, return_complex=True)
        zr = torch.stft(ref, n_fft, hop, n_fft, w, return_complex=True)
        se = torch.sqrt(ze.real ** 2 + ze.imag ** 2 + 1e-7)
        sr_ = torch.sqrt(zr.real ** 2 + zr.imag ** 2 + 1e-7)
        loss = loss + F.l1_loss(se, sr_) / (sr_.mean().detach() + 1e-4)
    return loss / 3.0


def pit_loss_batch(pred: torch.Tensor, tgt: torch.Tensor, n_active: torch.Tensor, mix_mono: torch.Tensor) -> torch.Tensor:
    """Variable-source PIT SI-SDR + Multi-Res STFT L1 + empty-slot suppression."""
    total = pred.new_tensor(0.0)
    bsz = pred.shape[0]
    for m in (1, 2, 3):
        mask = n_active == m
        if not mask.any():
            continue
        pm = pred[mask]      # (Bm, 3, L)
        tm = tgt[mask, :m]   # (Bm, m, L)
        mm = mix_mono[mask]  # (Bm, L)
        # Pairwise SI-SDR matrix (Bm, 3, m)
        sdr_mat = si_sdr(pm.unsqueeze(2), tm.unsqueeze(1))  # (Bm, 3, m)
        if m == 1:
            best_slot = sdr_mat[:, :, 0].argmax(dim=1)  # (Bm,)
            idx_b = torch.arange(pm.size(0), device=pm.device)
            matched_p = pm[idx_b, best_slot].unsqueeze(1)  # (Bm, 1, L)
            matched_sdr = sdr_mat[idx_b, best_slot, 0]     # (Bm,)
            # Unused slots
            slot_mask = torch.ones((pm.size(0), 3), dtype=torch.bool, device=pm.device)
            slot_mask[idx_b, best_slot] = False
            unused_p = pm[slot_mask].view(pm.size(0), 2, -1)
        elif m == 2:
            # 6 permutations of 2 distinct slots from 3
            pairs = ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1))
            scores = torch.stack([sdr_mat[:, a, 0] + sdr_mat[:, b, 1] for a, b in pairs], dim=1)
            best_p = scores.argmax(dim=1)
            matched_sdr = scores.gather(1, best_p.unsqueeze(1)).squeeze(1) * 0.5
            pair_t = torch.tensor(pairs, device=pm.device)[best_p]  # (Bm, 2)
            idx_b = torch.arange(pm.size(0), device=pm.device).unsqueeze(1)
            matched_p = pm[idx_b, pair_t]  # (Bm, 2, L)
            unused_slot = 3 - pair_t.sum(dim=1)  # since 0+1+2 = 3
            unused_p = pm[torch.arange(pm.size(0), device=pm.device), unused_slot].unsqueeze(1)
        else:
            perms = PERMS_3
            scores = torch.stack([sdr_mat[:, a, 0] + sdr_mat[:, b, 1] + sdr_mat[:, c, 2] for a, b, c in perms], dim=1)
            best_p = scores.argmax(dim=1)
            matched_sdr = scores.gather(1, best_p.unsqueeze(1)).squeeze(1) / 3.0
            perm_t = torch.tensor(perms, device=pm.device)[best_p]  # (Bm, 3)
            idx_b = torch.arange(pm.size(0), device=pm.device).unsqueeze(1)
            matched_p = pm[idx_b, perm_t]  # (Bm, 3, L)
            unused_p = None

        l_sdr = (-matched_sdr).clamp(min=-30.0, max=30.0).sum()
        l_stft = mr_stft_mag_l1(matched_p.reshape(-1, matched_p.shape[-1]), tm.reshape(-1, tm.shape[-1])) * pm.size(0)
        l_empty = 0.0
        if unused_p is not None:
            mix_rms = (mm.pow(2).mean(dim=-1, keepdim=True) + 1e-10).sqrt().clamp(min=1e-5)
            u_rms = (unused_p.pow(2).mean(dim=-1) + 1e-8).sqrt()
            l_empty = (u_rms / mix_rms).mean() * pm.size(0)
        total = total + l_sdr + 1.5 * l_stft + 4.0 * l_empty
    return total / float(bsz)


@torch.no_grad()
def eval_val_suite(model: SuDoRMRF3Stem, suite: dict) -> dict:
    model.eval()
    metrics = {}
    for mtype, (st, tg, m) in suite.items():
        preds = []
        for i in range(0, len(st), 32):
            xb = st[i:i + 32].to(DEVICE)
            preds.append(model(xb).float().cpu())
        pm = torch.cat(preds, dim=0)  # (N, 3, L)
        tm = tg[:, :m]                # (N, m, L)
        x_mono = 0.5 * (st[:, 0] + st[:, 1])  # (N, L)
        sdr_mat = si_sdr(pm.unsqueeze(2), tm.unsqueeze(1), soft_tau=1e-6)  # (N, 3, m)
        in_sdr = si_sdr(x_mono.unsqueeze(1).expand(-1, m, -1), tm, soft_tau=1e-6)  # (N, m)

        if m == 1:
            out_sdr = sdr_mat[:, :, 0].max(dim=1).values
            # For clean 1-src passthrough, report output reconstruction SI-SDR directly (in_sdr is +60 dB)
            metrics["1src_out_sdr"] = round(float(out_sdr.mean().item()), 3)
            continue
        elif m == 2:
            pairs = ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1))
            scores = torch.stack([(sdr_mat[:, a, 0] + sdr_mat[:, b, 1]) * 0.5 for a, b in pairs], dim=1)
            out_sdr = scores.max(dim=1).values
            sdri = (out_sdr - in_sdr.mean(dim=1)).mean().item()
        else:
            scores = torch.stack([(sdr_mat[:, a, 0] + sdr_mat[:, b, 1] + sdr_mat[:, c, 2]) / 3.0 for a, b, c in PERMS_3], dim=1)
            out_sdr = scores.max(dim=1).values
            sdri = (out_sdr - in_sdr.mean(dim=1)).mean().item()
        metrics[mtype] = round(float(sdri), 3)
    return metrics


def sample_batch_gpu(
    tr_w_gpu: torch.Tensor, tr_l: np.ndarray, tr_c_ids: np.ndarray,
    bg_w_gpu: torch.Tensor, bg_l: np.ndarray,
    batch_size: int, rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate an entire batch of stereo mixes & mono targets directly on GPU (~2 ms/batch)."""
    n_tr = len(tr_l)
    r_types = rng.random(batch_size)
    # 20% 1-src, 20% 2-src same-dir, 30% 2-src diff-dir, 30% 3-src
    ns = np.where(r_types < 0.20, 1, np.where(r_types < 0.70, 2, 3))
    idx_mat = np.zeros((batch_size, 3), dtype=np.int64)
    az_mat = np.zeros((batch_size, 3), dtype=np.float32)
    off_mat = np.zeros((batch_size, 3), dtype=np.int64)
    gain_mat = np.ones((batch_size, 3), dtype=np.float32)

    for b in range(batch_size):
        m = int(ns[b])
        picks = rng.choice(n_tr, size=m, replace=False)
        while m > 1 and len({tr_c_ids[p] for p in picks}) < m:
            picks = rng.choice(n_tr, size=m, replace=False)
        idx_mat[b, :m] = picks
        for k in range(m):
            vl = int(tr_l[picks[k]])
            if vl > TARGET_SAMPLES:
                off_mat[b, k] = int(rng.integers(0, vl - TARGET_SAMPLES + 1))
            if k > 0:
                gain_mat[b, k] = float(10.0 ** (rng.uniform(-12.0, 12.0) / 20.0))
        rt = r_types[b]
        if m == 1:
            az_mat[b, 0] = float(rng.uniform(-90.0, 90.0))
        elif m == 2 and rt < 0.40:
            a1 = float(rng.uniform(-80.0, 80.0))
            az_mat[b, 0] = a1
            az_mat[b, 1] = float(np.clip(a1 + rng.uniform(-10.0, 10.0), -90.0, 90.0))
        elif m == 2:
            a1 = float(rng.uniform(-90.0, 90.0))
            a2 = float(rng.uniform(-90.0, 90.0))
            while abs(a2 - a1) < 25.0:
                a2 = float(rng.uniform(-90.0, 90.0))
            az_mat[b, 0], az_mat[b, 1] = a1, a2
        else:
            az_mat[b, :3] = rng.uniform(-90.0, 90.0, size=3).astype(np.float32)

    # Gather (B, 3, 32000) crops on GPU
    b_idx = torch.from_numpy(idx_mat).to(DEVICE)          # (B, 3)
    raw = tr_w_gpu[b_idx].float()                         # (B, 3, 64000)
    t_base = torch.arange(TARGET_SAMPLES, device=DEVICE).view(1, 1, -1)
    t_off = torch.from_numpy(off_mat).to(DEVICE).unsqueeze(-1)
    crops = torch.gather(raw, 2, (t_base + t_off).expand(batch_size, 3, -1))  # (B, 3, 32000)

    # Active mask & random gains
    m_t = torch.from_numpy(ns).to(DEVICE)
    active = (torch.arange(3, device=DEVICE).view(1, 3) < m_t.unsqueeze(1)).float().unsqueeze(-1)
    crops = crops * active * torch.from_numpy(gain_mat).to(DEVICE).unsqueeze(-1)

    # Random occlusion smoothing on 25% of stems via 5-tap depthwise conv
    occ_mask = torch.rand(batch_size, 3, 1, device=DEVICE) < 0.25
    if occ_mask.any():
        k5 = torch.tensor([0.1, 0.2, 0.4, 0.2, 0.1], device=DEVICE).view(1, 1, 5)
        smooth = F.conv1d(crops.view(-1, 1, TARGET_SAMPLES), k5, padding=2).view_as(crops)
        crops = torch.where(occ_mask, smooth, crops)

    # Vectorized constant-power pan + fractional Woodworth ITD on GPU
    az_t = torch.from_numpy(az_mat).to(DEVICE)
    theta = torch.deg2rad(az_t + 90.0) * 0.5
    gl, gr = torch.cos(theta).unsqueeze(-1), torch.sin(theta).unsqueeze(-1)
    az_rad = torch.deg2rad(az_t)
    delay = (0.0875 / 343.0 * (az_rad + torch.sin(az_rad))) * SR  # (B, 3)

    def shift_gpu(sig: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        d_clamped = d.clamp(min=0.0).unsqueeze(-1)
        pos = (t_base.float() - d_clamped).clamp(0.0, TARGET_SAMPLES - 1.0001)
        i0 = pos.long()
        frac = pos - i0.float()
        s0 = torch.gather(sig, 2, i0.expand_as(sig))
        s1 = torch.gather(sig, 2, (i0 + 1).clamp(max=TARGET_SAMPLES - 1).expand_as(sig))
        return s0 * (1.0 - frac) + s1 * frac

    sl = shift_gpu(crops, delay) * gl
    sr_ch = shift_gpu(crops, -delay) * gr
    targets = 0.5 * (sl + sr_ch) * active                 # (B, 3, 32000)
    mix_l = sl.sum(dim=1)                                 # (B, 32000)
    mix_r = sr_ch.sum(dim=1)                              # (B, 32000)

    # Optional esc50_bg noise on 35% of mixtures
    if len(bg_l) > 0:
        bg_mask = torch.from_numpy((rng.random(batch_size) < 0.35).astype(np.float32)).to(DEVICE)
        bg_idx = torch.from_numpy(rng.integers(0, len(bg_l), size=batch_size)).to(DEVICE)
        bg_raw = bg_w_gpu[bg_idx].float()                 # (B, 64000)
        bg_off = np.array([int(rng.integers(0, max(1, int(bg_l[i]) - TARGET_SAMPLES + 1))) for i in bg_idx.cpu().numpy()])
        bg_crops = torch.gather(
            bg_raw, 1,
            torch.arange(TARGET_SAMPLES, device=DEVICE).view(1, -1) + torch.from_numpy(bg_off).to(DEVICE).unsqueeze(1),
        )
        bg_az = torch.from_numpy(rng.uniform(-90.0, 90.0, size=batch_size).astype(np.float32)).to(DEVICE)
        b_th = torch.deg2rad(bg_az + 90.0) * 0.5
        sig_rms = ((0.5 * (mix_l + mix_r)).pow(2).mean(dim=1, keepdim=True) + 1e-12).sqrt()
        bg_rms = (bg_crops.pow(2).mean(dim=1, keepdim=True) + 1e-12).sqrt()
        snr = torch.from_numpy(rng.uniform(4.0, 20.0, size=(batch_size, 1)).astype(np.float32)).to(DEVICE)
        b_scale = bg_mask.unsqueeze(1) * (sig_rms / (bg_rms * (10.0 ** (snr / 20.0))))
        mix_l = mix_l + bg_crops * torch.cos(b_th).unsqueeze(1) * b_scale
        mix_r = mix_r + bg_crops * torch.sin(b_th).unsqueeze(1) * b_scale

    master = torch.from_numpy((10.0 ** (rng.uniform(-6.0, 6.0, size=(batch_size, 1, 1)) / 20.0)).astype(np.float32)).to(DEVICE)
    stereo = torch.stack([mix_l, mix_r], dim=1) * master
    targets = targets * master
    return stereo, targets, m_t


def main():
    tr_w, tr_l, tr_c, va_w, va_l, va_c, bg_w, bg_l = load_stem_pools()
    print(f"Loaded pools -> train={len(tr_w)}, val={len(va_w)}, bg={len(bg_w)}", flush=True)
    val_suite = make_val_suite(va_w, va_l, va_c, bg_w, bg_l)

    tr_w_gpu = torch.from_numpy(tr_w).to(DEVICE)
    bg_w_gpu = torch.from_numpy(bg_w).to(DEVICE)
    _, tr_c_ids = np.unique(tr_c, return_inverse=True)

    torch.manual_seed(0)
    rng = np.random.default_rng(1234)
    model = SuDoRMRF3Stem().to(DEVICE)
    epochs = 24
    steps_per_epoch = 200
    batch_size = 32
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)

    best_score, best_ep, best_state, best_metrics = -1e9, -1, None, None
    t_start = time.perf_counter()

    for ep in range(epochs):
        model.train()
        ep_loss = 0.0
        valid_steps = 0
        for _ in range(steps_per_epoch):
            xb, tb, nb = sample_batch_gpu(tr_w_gpu, tr_l, tr_c_ids, bg_w_gpu, bg_l, batch_size, rng)
            mix_mono = 0.5 * (xb[:, 0] + xb[:, 1])

            opt.zero_grad()
            pred = model(xb)
            loss = pit_loss_batch(pred, tb, nb, mix_mono)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            valid_steps += 1
        sched.step()

        if (ep + 1) % 4 == 0 or ep == epochs - 1 or ep == 0:
            val_m = eval_val_suite(model, val_suite)
            mean_sdri = (val_m["2src_same"] + val_m["2src_diff"] + val_m["3src"]) / 3.0
            print(
                f"epoch {ep+1:2d}/{epochs} ({time.perf_counter()-t_start:.0f}s): loss={ep_loss/max(1, valid_steps):.3f} "
                f"val={val_m} mean_SI-SDRi={mean_sdri:.3f} dB",
                flush=True,
            )
            if np.isfinite(mean_sdri) and mean_sdri > best_score and val_m["1src_out_sdr"] >= 10.0:
                best_score, best_ep, best_metrics = mean_sdri, ep + 1, val_m
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_metrics = eval_val_suite(model, val_suite)
        best_ep = epochs
        best_score = (best_metrics["2src_same"] + best_metrics["2src_diff"] + best_metrics["3src"]) / 3.0

    payload = {
        "state": best_state,
        "config": {"enc_dim": 256, "bottleneck_dim": 128, "mid_dim": 256, "n_blocks": 8, "upsampling_depth": 4, "n_stems": 3},
        "epoch": best_ep,
        "val_sisdri": best_metrics,
        "sr": SR,
    }
    me_out = ME / "weights" / "neural_sep_3stem.pt"
    an_out = AN / "halo_analyzer" / "models" / "weights" / "neural_sep_3stem.pt"
    me_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, me_out)
    torch.save(payload, an_out)
    print(f"Saved best (ep={best_ep}, mean_SI-SDRi={best_score:.3f} dB): {an_out} ({an_out.stat().st_size} B)", flush=True)
    (ME / "diagnosis" / "neural_sep_train_metrics.json").write_text(
        json.dumps({"best_epoch": best_ep, "best_mean_sisdri": best_score, "val_sisdri": best_metrics}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
