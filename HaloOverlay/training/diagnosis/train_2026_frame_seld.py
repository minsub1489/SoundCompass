"""Train & calibrate 2026 Frame-Level Dual-Branch Stereo SED-SELD (frame_stereo_seld).

STRICT ZERO LEAKAGE:
  - Trains ONLY on:
      1) HaloOverlay/training/data_train (6,000 stereo scenes with exact onset/offset/az/dist)
      2) HaloOverlay/training/train_sfx/manifest.csv (split=='train') + 80% esc50_bg (with 20% Zero-Target bg/silence!)
      3) collect_train clean45 (537 UE clips, no halomix_)
  - Validates & calibrates per-class thresholds + Zero-Target sad_threshold ONLY on:
      HaloOverlay/training/data_val (1,200 scenes) + held-out 20% esc50_bg (96 Zero-Target clips).
  - NEVER touches data_test2_*, collect_test, or collect_map!

Saves full checkpoint to: HaloOverlay/training/weights/frame_stereo_seld.pt
"""
import copy
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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
from eval_gpu_classifier import calibrate_class_thresholds, compute_macro_f1, compute_top1  # noqa: E402
from evaluate import ang_err, fold_front  # noqa: E402
from halo_analyzer.models.frame_stereo_seld import (  # noqa: E402
    N_FRAMES,
    SR,
    TARGET_SAMPLES,
    Adapter as FrameSELDAdapter,
    FrameStereoSELD,
)
from train_neural_separator import load_stem_pools  # noqa: E402

N_CLASSES = len(CLASSES)
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
CACHE_DIR = ME / "diagnosis" / "game_feats"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _load_scene_2s_stereo(args) -> tuple[np.ndarray, list[tuple]]:
    wav_path, events = args
    x, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    elif x.shape[1] > 2:
        x = x[:, :2]
    t = torch.from_numpy(np.ascontiguousarray(x.T))  # (2, N)
    if sr != SR:
        t = AF.resample(t, sr, SR)
    max_n = 2 * SR
    if t.shape[1] < max_n:
        t = F.pad(t, (0, max_n - t.shape[1]))
    else:
        t = t[:, :max_n]
    return t.half().numpy(), events


def load_data_train_strong():
    cache = CACHE_DIR / "frame_seld_data_train_2s_v1.npz"
    if cache.exists():
        z = np.load(cache)
        return z["wavs"], z["ev_scene"], z["ev_cls"], z["ev_on"], z["ev_off"], z["ev_az"], z["ev_dist"]

    lab = pd.read_csv(ME / "data_train" / "labels.csv")
    tasks = []
    for _, g in lab.groupby("scene", sort=True):
        evs = [
            (CLS_TO_IDX[r.cls], float(r.onset), float(r.offset), float(fold_front(r.azimuth)), float(r.distance))
            for r in g.itertuples()
        ]
        tasks.append((ME / "data_train" / g["wav"].iloc[0], evs))

    print(f"Preloading {len(tasks)} data_train stereo 2s scenes at 32 kHz...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        loaded = list(ex.map(_load_scene_2s_stereo, tasks))

    wavs = []
    ev_scene, ev_cls, ev_on, ev_off, ev_az, ev_dist = [], [], [], [], [], []
    for si, (w, evs) in enumerate(loaded):
        wavs.append(w)
        for c, on, off, az, dist in evs:
            ev_scene.append(si)
            ev_cls.append(c)
            ev_on.append(on)
            ev_off.append(off)
            ev_az.append(az)
            ev_dist.append(dist)

    W = np.stack(wavs)
    es, ec, eo, ef, ea, ed = (
        np.array(ev_scene, np.int32),
        np.array(ev_cls, np.int32),
        np.array(ev_on, np.float32),
        np.array(ev_off, np.float32),
        np.array(ev_az, np.float32),
        np.array(ev_dist, np.float32),
    )
    np.savez(cache, wavs=W, ev_scene=es, ev_cls=ec, ev_on=eo, ev_off=ef, ev_az=ea, ev_dist=ed)
    return W, es, ec, eo, ef, ea, ed


def load_collect_train_clean():
    d = pd.read_csv(ME / "diagnosis" / "surround71" / "collect_train" / "labels.csv")
    d = d[d.clean45 & ~d.file.astype(str).str.startswith("halomix_")].reset_index(drop=True)
    base = ME / "diagnosis" / "surround71" / "collect_train" / "clips"
    wavs, clss = [], []
    res_cache: dict[int, AT.Resample] = {}
    win_n = int(1.8 * SR)
    for r in d.itertuples():
        x, sr = sf.read(str(base / r.file), dtype="float32", always_2d=True)
        mono = torch.from_numpy(np.ascontiguousarray(x.mean(axis=1)))
        if sr != SR:
            mono = res_cache.setdefault(sr, AT.Resample(sr, SR))(mono)
        if len(mono) < win_n:
            mono = F.pad(mono, (0, win_n - len(mono)))
        else:
            mono = mono[:win_n]
        wavs.append(mono.half().numpy())
        clss.append(CLS_TO_IDX[r.cls])
    return np.stack(wavs), np.array(clss, dtype=np.int32)


def load_val_data_and_zt(bg_val_wavs: np.ndarray, bg_val_lens: np.ndarray):
    lab = pd.read_csv(ME / "data_val" / "labels.csv")
    stereos, ys, single_mask, single_az, single_dist, non_dry = [], [], [], [], [], []
    res_cache: dict[int, AT.Resample] = {}
    for _, g in lab.groupby("scene", sort=True):
        x, sr = sf.read(str(ME / "data_val" / g["wav"].iloc[0]), dtype="float32", always_2d=True)
        if x.shape[1] == 1:
            x = np.repeat(x, 2, axis=1)
        a = max(0, int((float(g["onset"].min()) - 0.05) * sr))
        piece = x[a:a + sr]
        t = torch.from_numpy(np.ascontiguousarray(piece.T))
        if sr != SR:
            t = res_cache.setdefault(sr, AT.Resample(sr, SR))(t)
        if t.shape[1] < TARGET_SAMPLES:
            t = F.pad(t, (0, TARGET_SAMPLES - t.shape[1]))
        else:
            t = t[:, :TARGET_SAMPLES]
        stereos.append(t)
        y = np.zeros(N_CLASSES, dtype=np.float32)
        for c in g["cls"]:
            y[CLS_TO_IDX[c]] = 1.0
        ys.append(y)
        is_s = int(g["n_events"].iloc[0]) == 1
        single_mask.append(is_s)
        single_az.append(float(fold_front(g["azimuth"].iloc[0])))
        single_dist.append(float(g["distance"].iloc[0]))
        non_dry.append(str(g["acoustics"].iloc[0]) != "dry")

    # Build held-out Zero-Target (esc50_bg noise + low-level silence) clips for SAD calibration
    zt_clips = []
    rng = np.random.default_rng(2026)
    for i in range(len(bg_val_wavs)):
        vl = int(bg_val_lens[i])
        w = bg_val_wavs[i, :vl].astype(np.float32)
        if vl >= TARGET_SAMPLES:
            s0 = int(rng.integers(0, vl - TARGET_SAMPLES + 1))
            m = w[s0:s0 + TARGET_SAMPLES]
        else:
            m = np.pad(w, (0, TARGET_SAMPLES - vl))
        az = float(rng.uniform(-90.0, 90.0))
        th = np.radians(az + 90.0) * 0.5
        gain = float(10.0 ** (rng.uniform(-18.0, 0.0) / 20.0))
        st = np.stack([m * np.cos(th), m * np.sin(th)], axis=0) * gain
        zt_clips.append(torch.from_numpy(st.astype(np.float32)))
    # Add 16 quiet near-silence clips too
    for _ in range(16):
        zt_clips.append(torch.from_numpy(rng.normal(0, 1e-4, (2, TARGET_SAMPLES)).astype(np.float32)))

    return {
        "stereo": torch.stack(stereos),
        "y": np.stack(ys),
        "single_mask": np.array(single_mask, dtype=bool),
        "single_az": np.array(single_az, dtype=np.float32),
        "single_dist": np.array(single_dist, dtype=np.float32),
        "non_dry": np.array(non_dry, dtype=bool),
        "zt_stereo": torch.stack(zt_clips),
    }


def make_gpu_batch(
    dt_wavs_gpu: torch.Tensor, dt_ev_by_scene: list[list[tuple]],
    sfx_wavs_gpu: torch.Tensor, sfx_lens: np.ndarray, sfx_cls: np.ndarray,
    col_wavs_gpu: torch.Tensor, col_cls: np.ndarray,
    bg_tr_gpu: torch.Tensor, bg_tr_lens: np.ndarray,
    batch_size: int, rng: np.random.Generator,
):
    """Build mixed batch: 45% data_train (strong frames), 25% train_sfx overlaps, 12% collect_train, 18% Zero-Target."""
    xb = torch.zeros((batch_size, 2, TARGET_SAMPLES), dtype=torch.float32, device=DEVICE)
    sed_t = torch.zeros((batch_size, N_FRAMES, N_CLASSES), dtype=torch.float32, device=DEVICE)
    sad_t = torch.zeros((batch_size, N_FRAMES, 1), dtype=torch.float32, device=DEVICE)
    sp_t = torch.zeros((batch_size, N_FRAMES, N_CLASSES, 3), dtype=torch.float32, device=DEVICE)
    sp_m = torch.zeros((batch_size, N_FRAMES, N_CLASSES), dtype=torch.float32, device=DEVICE)

    n_dt = len(dt_wavs_gpu)
    n_sfx = len(sfx_wavs_gpu)
    n_col = len(col_wavs_gpu)
    n_bg = len(bg_tr_gpu)

    # Frame centres/bounds (0.05 s each)
    frame_s = np.arange(N_FRAMES, dtype=np.float32) * 0.05
    frame_e = frame_s + 0.05

    dt_pick_idx, dt_pick_off, dt_b = [], [], []
    sfx_jobs, col_jobs, zt_jobs = [], [], []

    for b in range(batch_size):
        r = rng.random()
        if r < 0.55:
            si = int(rng.integers(0, n_dt))
            evs = dt_ev_by_scene[si]
            min_on = min(e[1] for e in evs)
            # Mix standard 0.05s pre-onset crops (85%) AND sliding-window right-edge onsets (15%)
            if rng.random() < 0.85:
                t0 = float(np.clip(min_on - 0.05 + rng.uniform(-0.20, 0.20), 0.0, 0.99))
            else:
                t0 = float(np.clip(min_on - rng.uniform(0.50, 0.80), 0.0, 0.99))
            s_off = int(round(t0 * SR))
            dt_pick_idx.append(si)
            dt_pick_off.append(s_off)
            dt_b.append(b)
            for cls_i, on, off, az_f, dist_m in evs:
                on_rel, off_rel = on - t0, max(on - t0 + 0.12, off - t0)
                active_f = (frame_e > on_rel) & (frame_s < off_rel)
                if not np.any(active_f):
                    continue
                rad = np.radians(az_f)
                sed_t[b, active_f, cls_i] = 1.0
                sad_t[b, active_f, 0] = 1.0
                sp_t[b, active_f, cls_i, 0] = float(np.cos(rad))
                sp_t[b, active_f, cls_i, 1] = float(np.sin(rad))
                sp_t[b, active_f, cls_i, 2] = float(np.clip(dist_m, 1.0, 40.0))
                sp_m[b, active_f, cls_i] = 1.0
        elif r < 0.70:
            # 1..3 overlapping train_sfx stems with exact onset/offset & pan/ITD
            m_src = 1 if rng.random() < 0.30 else (2 if rng.random() < 0.70 else 3)
            picks = rng.choice(n_sfx, size=m_src, replace=False)
            while m_src > 1 and len({int(sfx_cls[p]) for p in picks}) < m_src:
                picks = rng.choice(n_sfx, size=m_src, replace=False)
            sfx_jobs.append((b, picks))
        elif r < 0.82:
            # collect_train clean45 single-event UE sound with random pan/ITD & onset shift
            ci = int(rng.integers(0, n_col))
            col_jobs.append((b, ci))
        else:
            # Explicit Zero-Target (esc50_bg noise or low-level room noise)
            zt_jobs.append(b)

    # Vectorized gather for data_train
    if dt_b:
        t_base = torch.arange(TARGET_SAMPLES, device=DEVICE).view(1, 1, -1)
        raw = dt_wavs_gpu[torch.tensor(dt_pick_idx, device=DEVICE)].float()
        offs = torch.tensor(dt_pick_off, device=DEVICE).view(-1, 1, 1)
        xb[torch.tensor(dt_b, device=DEVICE)] = torch.gather(raw, 2, (t_base + offs).expand(len(dt_b), 2, -1))

    idx_32k = torch.arange(TARGET_SAMPLES, device=DEVICE, dtype=torch.float32)

    def place_mono_stereo(mono_gpu: torch.Tensor, az_deg: float, gain: float) -> torch.Tensor:
        th = np.radians(az_deg + 90.0) * 0.5
        tau = 0.0875 / 343.0 * (np.radians(az_deg) + np.sin(np.radians(az_deg)))
        d = tau * SR
        def sh(sig, d_s):
            if d_s <= 1e-4:
                return sig
            pos = (idx_32k - d_s).clamp(0.0, TARGET_SAMPLES - 1.0001)
            i0 = pos.long()
            fr = pos - i0.float()
            return sig[i0] * (1.0 - fr) + sig[(i0 + 1).clamp(max=TARGET_SAMPLES - 1)] * fr
        return torch.stack([sh(mono_gpu, max(0.0, d)) * float(np.cos(th)), sh(mono_gpu, max(0.0, -d)) * float(np.sin(th))], dim=0) * gain

    for b, picks in sfx_jobs:
        mix = torch.zeros((2, TARGET_SAMPLES), dtype=torch.float32, device=DEVICE)
        for k_i, pi in enumerate(picks):
            vl = int(sfx_lens[pi])
            w = sfx_wavs_gpu[pi, :vl].float()
            dur_s = min(1.0, vl / float(SR))
            if vl >= TARGET_SAMPLES:
                s0 = int(rng.integers(0, vl - TARGET_SAMPLES + 1))
                seg = w[s0:s0 + TARGET_SAMPLES]
                on_s = float(rng.uniform(0.0, 0.45)) if rng.random() < 0.35 else 0.0
                if on_s > 0.0:
                    on_n = int(round(on_s * SR))
                    seg = torch.cat([torch.zeros(on_n, device=DEVICE), seg[:TARGET_SAMPLES - on_n]])
                off_s = 1.0
            else:
                on_s = float(rng.uniform(0.0, max(0.01, 0.90 - dur_s)))
                on_n = int(round(on_s * SR))
                seg = F.pad(w, (on_n, max(0, TARGET_SAMPLES - on_n - vl)))[:TARGET_SAMPLES]
                off_s = min(1.0, on_s + dur_s)

            dist_m = float(rng.uniform(2.0, 25.0))
            gain = (4.0 / dist_m) * float(10.0 ** (rng.uniform(-3.0, 3.0) / 20.0))
            az_f = float(rng.uniform(-90.0, 90.0))
            mix = mix + place_mono_stereo(seg, az_f, gain)

            cls_i = int(sfx_cls[pi])
            active_f = (frame_e > on_s) & (frame_s < max(on_s + 0.10, off_s))
            rad = np.radians(az_f)
            sed_t[b, active_f, cls_i] = 1.0
            sad_t[b, active_f, 0] = 1.0
            sp_t[b, active_f, cls_i, 0] = float(np.cos(rad))
            sp_t[b, active_f, cls_i, 1] = float(np.sin(rad))
            sp_t[b, active_f, cls_i, 2] = dist_m
            sp_m[b, active_f, cls_i] = 1.0

        # Add optional esc50_bg ambience (40%)
        if rng.random() < 0.40 and n_bg > 0:
            bi = int(rng.integers(0, n_bg))
            bl = int(bg_tr_lens[bi])
            bw = bg_tr_gpu[bi, :min(bl, TARGET_SAMPLES)].float()
            if len(bw) < TARGET_SAMPLES:
                bw = F.pad(bw, (0, TARGET_SAMPLES - len(bw)))
            m_rms = mix.pow(2).mean().sqrt().clamp(min=1e-5)
            b_rms = bw.pow(2).mean().sqrt().clamp(min=1e-5)
            snr = float(rng.uniform(3.0, 18.0))
            mix = mix + place_mono_stereo(bw, float(rng.uniform(-90.0, 90.0)), float(m_rms / (b_rms * (10.0 ** (snr / 20.0)))))
        xb[b] = mix

    for b, ci in col_jobs:
        w = col_wavs_gpu[ci].float()
        # clip onset around 0.30s in 1.8s buffer; place inside [0.05..0.85s]
        if rng.random() < 0.70:
            off = float(rng.uniform(-0.20, 0.30))
            s0 = max(0, min(len(w) - TARGET_SAMPLES, int(round((0.25 + off) * SR))))
            seg = w[s0:s0 + TARGET_SAMPLES]
            on_s = max(0.0, 0.05 - off)
        else:
            shift_s = float(rng.uniform(0.45, 0.80))
            sh_n = int(round(shift_s * SR))
            seg = torch.cat([torch.zeros(sh_n, device=DEVICE), w[int(0.25 * SR):int(0.25 * SR) + TARGET_SAMPLES - sh_n]])
            on_s = shift_s
        az_f = float(rng.uniform(-90.0, 90.0))
        dist_m = float(rng.uniform(3.0, 18.0))
        xb[b] = place_mono_stereo(seg, az_f, float(10.0 ** (rng.uniform(-6.0, 6.0) / 20.0)))
        cls_i = int(col_cls[ci])
        active_f = frame_e > on_s
        rad = np.radians(az_f)
        sed_t[b, active_f, cls_i] = 1.0
        sad_t[b, active_f, 0] = 1.0
        sp_t[b, active_f, cls_i, 0] = float(np.cos(rad))
        sp_t[b, active_f, cls_i, 1] = float(np.sin(rad))
        sp_t[b, active_f, cls_i, 2] = dist_m
        sp_m[b, active_f, cls_i] = 1.0

    for b in zt_jobs:
        if rng.random() < 0.85 and n_bg > 0:
            bi = int(rng.integers(0, n_bg))
            bl = int(bg_tr_lens[bi])
            bw = bg_tr_gpu[bi, :min(bl, TARGET_SAMPLES)].float()
            if len(bw) < TARGET_SAMPLES:
                bw = F.pad(bw, (0, TARGET_SAMPLES - len(bw)))
            xb[b] = place_mono_stereo(bw, float(rng.uniform(-90.0, 90.0)), float(10.0 ** (rng.uniform(-18.0, 0.0) / 20.0)))
        else:
            xb[b] = torch.randn((2, TARGET_SAMPLES), device=DEVICE) * float(10.0 ** (rng.uniform(-75.0, -45.0) / 20.0))

    # ACS: 50% Stereo L <-> R flip
    acs = torch.from_numpy((rng.random(batch_size) < 0.5).astype(bool)).to(DEVICE)
    if acs.any():
        xb[acs] = xb[acs][:, [1, 0]]
        sp_t[acs, :, :, 1] = -sp_t[acs, :, :, 1]

    # Random master gain +/- 6 dB
    g = torch.from_numpy((10.0 ** (rng.uniform(-6.0, 6.0, size=(batch_size, 1, 1)) / 20.0)).astype(np.float32)).to(DEVICE)
    xb = xb * g
    return xb, sed_t, sad_t, sp_t, sp_m


@torch.no_grad()
def evaluate_val(model: FrameStereoSELD, val_data: dict, amp_dtype) -> dict:
    model.eval()
    st = val_data["stereo"]
    seds, sads, accs = [], [], []
    for i in range(0, len(st), 64):
        xb = st[i:i + 64].to(DEVICE)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
            a, b, c = model(xb)
        seds.append(a.float().cpu()); sads.append(b.float().cpu()); accs.append(c.float().cpu())
    sed_np = torch.cat(seds).numpy()
    sad_np = torch.cat(sads).numpy()
    acc_np = torch.cat(accs).numpy()

    zt_st = val_data["zt_stereo"]
    zt_seds, zt_sads = [], []
    for i in range(0, len(zt_st), 64):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
            a, b, _ = model(zt_st[i:i + 64].to(DEVICE))
        zt_seds.append(a.float().cpu()); zt_sads.append(b.float().cpu())
    zt_sed = torch.cat(zt_seds).numpy()
    zt_sad = torch.cat(zt_sads).numpy()

    def decode_probs(sd, sa):
        sp = 1.0 / (1.0 + np.exp(-np.clip(sd, -30.0, 30.0)))
        sap = 1.0 / (1.0 + np.exp(-np.clip(sa[:, :, 0], -30.0, 30.0)))
        return (sp * (0.35 + 0.65 * sap[:, :, None])).max(axis=1), sap.max(axis=1)

    p_val, sad_val = decode_probs(sed_np, sad_np)
    p_zt, sad_zt = decode_probs(zt_sed, zt_sad)
    t1 = compute_top1(p_val, val_data["y"])
    mf1 = compute_macro_f1(p_val, val_data["y"], 0.4)

    # Spatial accuracy on single-source data_val
    sm = val_data["single_mask"]
    sed_p = 1.0 / (1.0 + np.exp(-np.clip(sed_np[sm], -30.0, 30.0)))
    sad_p = 1.0 / (1.0 + np.exp(-np.clip(sad_np[sm, :, 0], -30.0, 30.0)))
    az_errs, dist_errs = [], []
    gt_y = val_data["y"][sm].argmax(axis=1)
    for i, c_idx in enumerate(gt_y):
        w = (sed_p[i, :, c_idx] ** 2) * (sad_p[i] + 0.1)
        ws = float(w.sum()) + 1e-9
        ax = float((acc_np[sm][i, :, c_idx, 0] * w).sum() / ws)
        ay = float((acc_np[sm][i, :, c_idx, 1] * w).sum() / ws)
        dd = float((acc_np[sm][i, :, c_idx, 2] * w).sum() / ws)
        pred_az = float(np.degrees(np.arctan2(ay, max(ax, 1e-6))))
        az_errs.append(float(ang_err(pred_az, float(val_data["single_az"][sm][i]))))
        if val_data["non_dry"][sm][i]:
            dist_errs.append(abs(dd - float(val_data["single_dist"][sm][i])))

    # Zero-target FPR at sad_th=0.35 & sed_th=0.4
    zt_active = (sad_zt >= 0.35) & (p_zt.max(axis=1) >= 0.4)
    zt_fpr = float(zt_active.mean())
    return {
        "val_top1": round(t1, 4),
        "val_mf1": round(mf1, 4),
        "zt_fpr": round(zt_fpr, 4),
        "single_az_mae": round(float(np.mean(az_errs)), 2),
        "dist_mae": round(float(np.mean(dist_errs)), 2),
        "p_val": p_val,
        "sad_val": sad_val,
        "p_zt": p_zt,
        "sad_zt": sad_zt,
    }


def main():
    dt_w, es, ec, eo, ef, ea, ed = load_data_train_strong()
    dt_ev = [[] for _ in range(len(dt_w))]
    for si, c, on, off, az, dist in zip(es, ec, eo, ef, ea, ed):
        dt_ev[int(si)].append((int(c), float(on), float(off), float(az), float(dist)))

    tr_w, tr_l, tr_c, _, _, _, bg_w, bg_l = load_stem_pools()
    _, tr_c_ids = np.unique(tr_c, return_inverse=True)
    # Match SFX classes into CLASSES indices cleanly
    sfx_cls = np.array([CLS_TO_IDX.get(c, 0) for c in tr_c], dtype=np.int32)
    col_w, col_cls = load_collect_train_clean()

    # Deterministic 80/20 split of esc50_bg -> zero leakage!
    bg_tr_mask = (np.arange(len(bg_w)) % 5) != 0
    bg_va_mask = ~bg_tr_mask
    val_data = load_val_data_and_zt(bg_w[bg_va_mask], bg_l[bg_va_mask])

    dt_w_gpu = torch.from_numpy(dt_w).to(DEVICE)
    sfx_w_gpu = torch.from_numpy(tr_w).to(DEVICE)
    col_w_gpu = torch.from_numpy(col_w).to(DEVICE)
    bg_tr_gpu = torch.from_numpy(bg_w[bg_tr_mask]).to(DEVICE)
    bg_tr_lens = bg_l[bg_tr_mask]

    print(
        f"Loaded leak-free sources -> data_train={len(dt_w)}, train_sfx={len(tr_w)}, "
        f"collect_clean45={len(col_w)}, bg_tr={len(bg_tr_gpu)} | val={len(val_data['y'])}, zt_val={len(val_data['zt_stereo'])}",
        flush=True,
    )

    torch.manual_seed(0)
    rng = np.random.default_rng(42)
    model = FrameStereoSELD(CLASSES, use_pretrained_eat=True).to(DEVICE)
    # Warm-start global semantic residual head from efficientat_mn10_short.pt
    short_head_path = ME / "weights" / "heads" / "efficientat_mn10_short.pt"
    if not short_head_path.exists():
        short_head_path = ROOT / "HaloOverlay" / "analyzer" / "halo_analyzer" / "models" / "weights" / "efficientat_mn10_short.pt"
    if short_head_path.exists():
        sh_ck = torch.load(short_head_path, map_location="cpu", weights_only=True)
        model.sem_head.load_state_dict(sh_ck["state"])
        nn.init.zeros_(model.sed_head[-1].weight)
        nn.init.zeros_(model.sed_head[-1].bias)
        print(f"Warm-started sem_head from {short_head_path} (zero-init sed_head[-1])", flush=True)

    # Keep EfficientAT backbone AND warm-started sem_head frozen as semantic anchor;
    # bounded 1.5*tanh(sed_head) learns 50ms frame timing, overlap boosting, & UE domain residual!
    model.eat.eval()
    model.eat.requires_grad_(False)
    model.sem_head.eval()
    model.sem_head.requires_grad_(False)
    model.freeze_eat_bn()
    other_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params (spatial+neck+frame_heads): {sum(p.numel() for p in other_params):,}", flush=True)

    epochs = 18
    steps_per_epoch = 200
    batch_size = 32
    opt = torch.optim.AdamW(other_params, lr=4e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    amp_dtype = torch.bfloat16 if (DEVICE == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    ema.freeze_eat_bn()

    best_score, best_ep, best_state = -1e9, -1, None
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        model.freeze_eat_bn()
        ep_loss = 0.0
        for _ in range(steps_per_epoch):
            xb, sed_t, sad_t, sp_t, sp_m = make_gpu_batch(
                dt_w_gpu, dt_ev, sfx_w_gpu, tr_l, sfx_cls, col_w_gpu, col_cls, bg_tr_gpu, bg_tr_lens, batch_size, rng,
            )
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
                sed_lg, sad_lg, acc = model(xb)
            sed_lg, sad_lg, acc = sed_lg.float(), sad_lg.float(), acc.float()

            # Decoupled training: sad_head trains on ALL (incl. Zero-Target),
            # while SED (ASL frame + clip BCE) trains on target clips so Zero-Target never suppresses classes!
            active_clip = sad_t.max(dim=1).values[:, 0] > 0.5
            if active_clip.any():
                sl = sed_lg[active_clip]
                st = sed_t[active_clip]
                p_f = torch.sigmoid(sl)
                xs_pos = p_f.clamp(min=1e-6)
                xs_neg = (1.0 - p_f + 0.05).clamp(max=1.0, min=1e-6)
                los_pos = st * torch.log(xs_pos) * ((1.0 - xs_pos) ** 0.5)
                los_neg = (1.0 - st) * torch.log(xs_neg) * ((1.0 - xs_neg) ** 3.0)
                l_frame = -(los_pos + los_neg).mean() * 4.0
                clip_lg = sl.max(dim=1).values
                clip_t = st.max(dim=1).values
                l_clip = F.binary_cross_entropy_with_logits(clip_lg, clip_t * 0.98 + 0.01)
            else:
                l_frame = sed_lg.sum() * 0.0
                l_clip = sed_lg.sum() * 0.0
            l_sad = F.binary_cross_entropy_with_logits(sad_lg, sad_t * 0.98 + 0.01)

            # Masked spatial ACCDOA loss (cos_az, sin_az, log(dist))
            denom = sp_m.sum().clamp(min=1.0)
            l_az = (F.smooth_l1_loss(acc[..., :2], sp_t[..., :2], reduction="none").sum(dim=-1) * sp_m).sum() / denom
            l_dist = (F.smooth_l1_loss(torch.log(acc[..., 2]), torch.log(sp_t[..., 2].clamp(min=1.0)), reduction="none") * sp_m).sum() / denom
            loss = 0.25 * l_frame + 1.8 * l_clip + 1.0 * l_sad + 1.5 * l_az + 0.35 * l_dist

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.995).add_(pn, alpha=0.005)
            ep_loss += float(loss.item())
        sched.step()

        if (ep + 1) % 2 == 0 or ep == epochs - 1 or ep == 0:
            vm = evaluate_val(ema, val_data, amp_dtype)
            sc = 0.45 * vm["val_top1"] + 0.45 * vm["val_mf1"] - 0.15 * vm["zt_fpr"] - 0.005 * vm["single_az_mae"]
            print(
                f"ep {ep+1:2d}/{epochs} ({time.perf_counter()-t0:.0f}s): loss={ep_loss/steps_per_epoch:.3f} "
                f"val_top1={vm['val_top1']:.4f} val_mf1={vm['val_mf1']:.4f} zt_fpr={vm['zt_fpr']:.4f} "
                f"az_mae={vm['single_az_mae']:.2f} dist_mae={vm['dist_mae']:.2f} score={sc:.4f}",
                flush=True,
            )
            if sc > best_score:
                best_score, best_ep = sc, ep + 1
                best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}

    ema.load_state_dict(best_state)
    vm = evaluate_val(ema, val_data, amp_dtype)

    # KIST 2026 Decision Calibration strictly on data_val + held-out Zero-Target val
    def _gate_vec(sad_arr, th):
        return np.where(sad_arr < th, 0.25 * ((sad_arr / max(th, 1e-4)) ** 2), 1.0)

    best_sad_th = 0.35
    for sth in np.linspace(0.20, 0.75, 23):
        zt_g = _gate_vec(vm["sad_zt"], float(sth))
        zt_fpr = float(((vm["p_zt"] * zt_g[:, None]).max(axis=1) >= 0.25).mean())
        val_rec = float((vm["sad_val"] >= sth).mean())
        if zt_fpr <= 0.04 and val_rec >= 0.94:
            best_sad_th = float(sth)
            break
    else:
        for sth in np.linspace(0.25, 0.85, 25):
            zt_g = _gate_vec(vm["sad_zt"], float(sth))
            zt_fpr = float(((vm["p_zt"] * zt_g[:, None]).max(axis=1) >= 0.25).mean())
            if zt_fpr <= 0.05:
                best_sad_th = float(sth)
                break

    sad_gate_val = _gate_vec(vm["sad_val"], best_sad_th)
    p_val_gated = vm["p_val"] * sad_gate_val[:, None]
    cal_ths = calibrate_class_thresholds(p_val_gated, val_data["y"], grid=np.linspace(0.25, 0.75, 21))
    cal_mf1 = compute_macro_f1(p_val_gated, val_data["y"], cal_ths)
    sad_gate_zt = _gate_vec(vm["sad_zt"], best_sad_th)
    cal_zt_fpr = float(((vm["p_zt"] * sad_gate_zt[:, None]) >= cal_ths).any(axis=1).mean())

    print(
        f"Calibrated (ep={best_ep}): sad_th={best_sad_th:.2f}, val_top1={vm['val_top1']:.4f}, "
        f"val_mf1_cal={cal_mf1:.4f}, zt_fpr_cal={cal_zt_fpr:.4f}",
        flush=True,
    )
    print(f"  class_thresholds: { {c: round(float(t), 3) for c, t in zip(CLASSES, cal_ths)} }", flush=True)

    payload = {
        "state": best_state,
        "classes": CLASSES,
        "epoch": best_ep,
        "sad_threshold": best_sad_th,
        "class_thresholds": {c: float(t) for c, t in zip(CLASSES, cal_ths)},
        "val_metrics": {
            "val_top1": vm["val_top1"],
            "val_mf1_raw": vm["val_mf1"],
            "val_mf1_cal": round(cal_mf1, 4),
            "zt_fpr_cal": round(cal_zt_fpr, 4),
            "single_az_mae": vm["single_az_mae"],
            "dist_mae": vm["dist_mae"],
        },
    }
    out_me = ME / "weights" / "frame_stereo_seld.pt"
    out_me.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_me)
    print(f"Saved: {out_me} ({out_me.stat().st_size} B)", flush=True)
    del dt_w_gpu, sfx_w_gpu, col_w_gpu, bg_tr_gpu
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
