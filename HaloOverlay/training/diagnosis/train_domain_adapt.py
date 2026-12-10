"""P1 #3/#4: Real-UE Domain Adaptation & Teacher Pseudo-Labeling.

Steps:
  1. Teacher Pseudo-Labeling: run `eat_strong_ft.pt` on 1.0 s windows (0.5 s hop) of
     `surround71/ue_solo2/loopback.wav`, retaining windows with max confidence >= 0.80.
  2. Stage 1 (StrongEnsemble UE Adaptation): 1:1 balanced training between
     (OnlineSynth2H + data_train) and real UE (collect_train clean45 +
     surround71/collect_train loopback downmix + ue_solo2 pseudo-labels).
     Calibrates [0.25, 0.55] thresholds strictly on `data_val` and updates
     `strong_ensemble_ft.pt` (< 10 MB) ONLY if keeping/improving `data_val`
     while strictly improving held-out `collect_test`.
  3. Stage 2 (Native 7.1 UE Adaptation): fine-tunes `frame_surround71_seld.pt`
     (Frozen-BN) on 1:1 balanced `OnlineSynth2H(7.1)` + real 8ch UE (`surround71/collect_train`
     live 8ch windows + gap ZT negatives + `ue_solo2` 8ch pseudo-labels),
     saving `HaloOverlay/training/weights/frame_surround71_seld_ue.pt`.

STRICT ZERO LEAKAGE: never trains or calibrates on `surround71/collect_test`,
`data_test2_*`, `data71`, or `collect_map`.
"""
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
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
    calibrate_class_thresholds,
    compute_macro_f1,
    compute_top1,
    load_collect_test,
)
from evaluate import ang_err  # noqa: E402
from halo_analyzer.models.eat_backbone import apply_eat_lora  # noqa: E402
from halo_analyzer.models.frame_surround71_seld import (  # noqa: E402
    N_FRAMES,
    SR,
    TARGET_SAMPLES,
    FrameSurround71SELD,
)
from halo_analyzer.models.head_strong_ensemble import StrongGatedFusionHead  # noqa: E402
from halo_analyzer.surround import surround_peaks  # noqa: E402
from online_synth_2h import OnlineSynth2H  # noqa: E402
from train_2026_frame_seld import (  # noqa: E402
    load_collect_train_clean,
    load_data_train_strong,
    load_val_data_and_zt,
)
from train_neural_separator import load_stem_pools  # noqa: E402
from train_strong_backbone import (  # noqa: E402
    EatClassifier,
    Mn40Classifier,
    extract_pair_features,
    find_eat_large_snapshot,
    freeze_all_bn,
)

N_CLASSES = len(CLASSES)
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
S71_DIR = ME / "diagnosis" / "surround71"


def fold_71_to_mono_torch(x8: torch.Tensor) -> torch.Tensor:
    """Fold (..., 8, N) 7.1 audio to (..., N) mono using ITU/Windows speaker mix (excluding LFE)."""
    left = x8[..., 0, :] + 0.7071 * x8[..., 2, :] + 0.7071 * x8[..., 6, :] + 0.5 * x8[..., 4, :]
    right = x8[..., 1, :] + 0.7071 * x8[..., 2, :] + 0.7071 * x8[..., 7, :] + 0.5 * x8[..., 5, :]
    return 0.5 * (left + right)


def load_8ch_32k(wav_path: Path) -> tuple[torch.Tensor, float]:
    """Read multi-channel wav and resample to 32 kHz float16 tensor (8, N) on CPU."""
    x, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    xt = torch.from_numpy(np.ascontiguousarray(x.T))
    if sr != SR:
        xt = AT.Resample(sr, SR)(xt)
    return xt.half(), float(xt.shape[1] / SR)


@torch.no_grad()
def mine_ue_solo2_pseudo_labels(eat_m: EatClassifier, amp_dtype, conf_th: float = 0.80) -> dict:
    """Run eat_strong_ft Teacher over 1.0 s windows (0.5 s hop) of ue_solo2/loopback.wav."""
    u2_path = S71_DIR / "ue_solo2" / "loopback.wav"
    xt_8ch, dur_s = load_8ch_32k(u2_path)
    hop_n = int(0.5 * SR)
    wins_8, wins_mono = [], []
    for s0 in range(0, xt_8ch.shape[1] - TARGET_SAMPLES + 1, hop_n):
        seg8 = xt_8ch[:, s0:s0 + TARGET_SAMPLES].float()
        rms = float(seg8[[0, 1, 2, 4, 5, 6, 7]].pow(2).mean().sqrt())
        if rms < 1e-3:
            continue
        wins_8.append(seg8.half())
        wins_mono.append(fold_71_to_mono_torch(seg8))

    if not wins_mono:
        return {"mono": torch.zeros((0, TARGET_SAMPLES)), "x8": torch.zeros((0, 8, TARGET_SAMPLES), dtype=torch.half),
                "y": torch.zeros((0, N_CLASSES)), "az": np.zeros(0, np.float32), "has_az": np.zeros(0, bool)}

    mono_t = torch.stack(wins_mono, dim=0)
    eat_m.eval()
    probs_all = []
    for i in range(0, len(mono_t), 32):
        xb = mono_t[i:i + 32].to(DEVICE)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
            lg = eat_m(xb, spec_aug=False)
        probs_all.append(torch.sigmoid(lg.float()).cpu())
    probs = torch.cat(probs_all, dim=0)
    keep = probs.max(dim=1).values >= conf_th
    kept_idx = torch.where(keep)[0].tolist()

    kept_8, kept_m, kept_y, kept_az, kept_has_az = [], [], [], [], []
    for idx in kept_idx:
        p = probs[idx]
        y = (p >= conf_th).float()
        if y.sum() == 0:
            y[int(torch.argmax(p))] = 1.0
        seg8 = wins_8[idx]
        # Compute physics azimuth peak over trailing 0.5 s of the 8ch window
        peaks = surround_peaks(seg8.float().numpy().T, SR, max_peaks=1)
        kept_8.append(seg8)
        kept_m.append(wins_mono[idx])
        kept_y.append(y)
        kept_az.append(float(peaks[0][0]) if peaks else 0.0)
        kept_has_az.append(bool(peaks))

    cls_counts = {}
    if kept_y:
        yc = torch.stack(kept_y).sum(dim=0)
        cls_counts = {CLASSES[j]: int(yc[j].item()) for j in range(N_CLASSES) if yc[j] > 0}
    print(f"ue_solo2 pseudo-labels (>= {conf_th:.2f}): {len(kept_m)}/{len(wins_mono)} non-silent windows ({dur_s:.0f}s) | {cls_counts}", flush=True)
    return {
        "mono": torch.stack(kept_m) if kept_m else torch.zeros((0, TARGET_SAMPLES)),
        "x8": torch.stack(kept_8) if kept_8 else torch.zeros((0, 8, TARGET_SAMPLES), dtype=torch.half),
        "y": torch.stack(kept_y) if kept_y else torch.zeros((0, N_CLASSES)),
        "az": np.array(kept_az, dtype=np.float32),
        "has_az": np.array(kept_has_az, dtype=bool),
    }


def load_collect_train_8ch_windows() -> dict:
    """Extract live 8ch event windows + exact overlapping frame labels + clean gap ZT slices from surround71/collect_train."""
    ct_dir = S71_DIR / "collect_train"
    df = pd.read_csv(ct_dir / "labels.csv")
    meta = json.loads((ct_dir / "loopback.wav.json").read_text(encoding="utf-8"))
    t0 = float(meta["t0"])
    xt_8ch, dur_s = load_8ch_32k(ct_dir / "loopback.wav")

    evs = []
    for r in df.itertuples():
        s_rel = float(r.start) - t0
        d_rel = float(r.dur)
        if 0.0 <= s_rel <= dur_s - 0.3:
            evs.append({
                "cls_i": CLS_TO_IDX[r.cls],
                "start": s_rel,
                "end": min(dur_s, s_rel + max(0.10, d_rel)),
                "az": float(r.az),
                "dist": float(np.clip(float(r.dist_m), 1.0, 40.0)),
            })

    # Pre-slice 1.6 s around each live event (starting at s_rel - 0.35) so training can jitter crop cleanly
    pre_s = 0.35
    ctx_s = 1.60
    ctx_n = int(round(ctx_s * SR))
    ctx_8ch, ctx_start_t, ctx_evs, mono_1s, mono_y = [], [], [], [], []
    for ev in evs:
        w0 = float(np.clip(ev["start"] - pre_s, 0.0, dur_s - ctx_s))
        i0 = int(round(w0 * SR))
        seg = xt_8ch[:, i0:i0 + ctx_n]
        if seg.shape[1] < ctx_n:
            seg = F.pad(seg, (0, ctx_n - seg.shape[1]))
        overlapping = [
            e for e in evs
            if e["end"] > w0 and e["start"] < w0 + ctx_s
        ]
        ctx_8ch.append(seg)
        ctx_start_t.append(w0)
        ctx_evs.append(overlapping)

        # Fixed 1.0 s crop (onset - 0.05 s) for Stage 1 StrongEnsemble downmix
        m0 = float(np.clip(ev["start"] - 0.05, 0.0, dur_s - 1.0))
        mi0 = int(round(m0 * SR))
        m_seg = xt_8ch[:, mi0:mi0 + TARGET_SAMPLES].float()
        mono_1s.append(fold_71_to_mono_torch(m_seg))
        ym = torch.zeros(N_CLASSES, dtype=torch.float32)
        for e in evs:
            if e["end"] > m0 + 0.02 and e["start"] < m0 + 0.98:
                ym[e["cls_i"]] = 1.0
        mono_y.append(ym)

    # Extract quiet Zero-Target 8ch 1.0 s slices from gaps >= 0.4 s away from all events
    zt_8ch = []
    for sec in np.arange(1.0, dur_s - 2.0, 2.5):
        w0, w1 = float(sec), float(sec) + 1.0
        if any(e["end"] > w0 - 0.4 and e["start"] < w1 + 0.4 for e in evs):
            continue
        i0 = int(round(w0 * SR))
        seg = xt_8ch[:, i0:i0 + TARGET_SAMPLES]
        if seg.shape[1] == TARGET_SAMPLES:
            zt_8ch.append(seg)

    print(f"surround71/collect_train 8ch: {len(ctx_8ch)} live events (dur={dur_s:.0f}s), {len(zt_8ch)} clean ZT gaps", flush=True)
    return {
        "ctx_8ch": torch.stack(ctx_8ch),
        "ctx_start_t": np.array(ctx_start_t, dtype=np.float32),
        "ctx_evs": ctx_evs,
        "mono_1s": torch.stack(mono_1s),
        "mono_y": torch.stack(mono_y),
        "zt_8ch": torch.stack(zt_8ch) if zt_8ch else torch.zeros((0, 8, TARGET_SAMPLES), dtype=torch.half),
    }


def stage1_strong_ensemble_adapt(
    eat_m: EatClassifier,
    mn_m: Mn40Classifier,
    syn: OnlineSynth2H,
    dt_w,
    dt_ev,
    col_w,
    col_cls,
    lb_data: dict,
    pseudo: dict,
    val_mono: torch.Tensor,
    val_y: np.ndarray,
    amp_dtype,
) -> dict:
    """1:1 balanced StrongGatedFusionHead UE adaptation with strict data_val + collect_test verification."""
    print("\n=== Stage 1: Real-UE Domain Adaptation for StrongGatedFusionHead ===", flush=True)
    head_path = AN / "halo_analyzer" / "models" / "weights" / "strong_ensemble_ft.pt"
    orig_ck = torch.load(head_path, map_location="cpu", weights_only=True)

    # Extract baseline StrongEnsemble metrics on data_val & held-out collect_test (read-only gate)
    col_test = load_collect_test()
    ct_1s = torch.from_numpy(np.stack(col_test["clips_1s"]).astype(np.float32))
    ct_025s = torch.from_numpy(np.stack(col_test["clips_025s"]).astype(np.float32))
    # Zero-pad 0.25s to 1.0s at 32k using same Resample helper
    res48 = AT.Resample(col_test["sr"], SR)
    ct_1s_32 = res48(ct_1s)[:, :TARGET_SAMPLES]
    ct_025_32 = res48(ct_025s)[:, :TARGET_SAMPLES]

    fe_va, fm_va = extract_pair_features(eat_m, mn_m, val_mono, amp_dtype)
    fe_ct1, fm_ct1 = extract_pair_features(eat_m, mn_m, ct_1s_32, amp_dtype)
    fe_ct025, fm_ct025 = extract_pair_features(eat_m, mn_m, ct_025_32, amp_dtype)

    base_head = StrongGatedFusionHead(
        dim_eat=int(orig_ck.get("dim_eat", 1024)),
        dim_mn40=int(orig_ck.get("dim_mn40", 3840)),
        dim_clap=int(orig_ck.get("dim_clap", 0)),
        hidden=int(orig_ck.get("hidden", 320)),
        n_cls=N_CLASSES,
    ).to(DEVICE)
    base_head.load_state_dict(orig_ck["state"])
    base_head.eval()
    with torch.no_grad():
        p_va_b = torch.sigmoid(base_head(fe_va.to(DEVICE), fm_va.to(DEVICE))).cpu().numpy()
        p_ct1_b = torch.sigmoid(base_head(fe_ct1.to(DEVICE), fm_ct1.to(DEVICE))).cpu().numpy()
        p_ct025_b = torch.sigmoid(base_head(fe_ct025.to(DEVICE), fm_ct025.to(DEVICE))).cpu().numpy()
    orig_ths = np.array([float(orig_ck["class_thresholds"].get(c, 0.4)) for c in CLASSES], dtype=np.float32)
    base_metrics = {
        "val_top1": round(compute_top1(p_va_b, val_y), 4),
        "val_mf1": round(compute_macro_f1(p_va_b, val_y, orig_ths), 4),
        "collect_test_top1_1s": round(compute_top1(p_ct1_b, col_test["y"]), 4),
        "collect_test_top1_025s": round(compute_top1(p_ct025_b, col_test["y"]), 4),
    }
    print(f"Baseline strong_ensemble_ft: {base_metrics}", flush=True)

    # Build Synthetic + data_train bank
    rng = np.random.default_rng(314)
    syn_wavs, syn_ys = [], []
    for _ in range(112):
        sb = syn.sample_batch(32, rng, return_stems=False, include_zt=False)
        syn_wavs.append((0.5 * (sb["x"][:, 0] + sb["x"][:, 1])).cpu())
        syn_ys.append(sb["sed"].max(dim=1).values.cpu())
    for i in range(len(dt_w)):
        evs = dt_ev[i]
        t0 = float(np.clip(min(e[1] for e in evs) - 0.05, 0.0, 0.99))
        s0 = int(round(t0 * SR))
        w = torch.from_numpy(dt_w[i, :, s0:s0 + TARGET_SAMPLES].astype(np.float32))
        syn_wavs.append((0.5 * (w[0] + w[1])).unsqueeze(0))
        y = torch.zeros((1, N_CLASSES))
        for c_i, *_ in evs:
            y[0, int(c_i)] = 1.0
        syn_ys.append(y)
    syn_mono = torch.cat(syn_wavs, dim=0)
    syn_y = torch.cat(syn_ys, dim=0)

    # Build Real-UE bank (collect_train clean45 + surround71/collect_train downmix + ue_solo2 pseudo)
    ue_wavs, ue_ys = [], []
    for i in range(len(col_w)):
        for off in (0.15, 0.25, 0.35):
            s0 = int(round(off * SR))
            ue_wavs.append(torch.from_numpy(col_w[i, s0:s0 + TARGET_SAMPLES].astype(np.float32)).unsqueeze(0))
            y = torch.zeros((1, N_CLASSES))
            y[0, int(col_cls[i])] = 1.0
            ue_ys.append(y)
    ue_wavs.append(lb_data["mono_1s"])
    ue_ys.append(lb_data["mono_y"])
    if len(pseudo["mono"]) > 0:
        ue_wavs.append(pseudo["mono"])
        ue_ys.append(pseudo["y"])
    ue_mono = torch.cat(ue_wavs, dim=0)
    ue_y = torch.cat(ue_ys, dim=0)
    print(f"Stage 1 feature pools: synth+dt={len(syn_mono)}, real_ue={len(ue_mono)}", flush=True)

    fe_syn, fm_syn = extract_pair_features(eat_m, mn_m, syn_mono, amp_dtype)
    fe_ue, fm_ue = extract_pair_features(eat_m, mn_m, ue_mono, amp_dtype)

    fe_syn_g, fm_syn_g, y_syn_g = fe_syn.to(DEVICE), fm_syn.to(DEVICE), syn_y.to(DEVICE)
    fe_ue_g, fm_ue_g, y_ue_g = fe_ue.to(DEVICE), fm_ue.to(DEVICE), ue_y.to(DEVICE)
    fe_va_g, fm_va_g = fe_va.to(DEVICE), fm_va.to(DEVICE)

    # Try 1:1 balanced fine-tuning from strong_ensemble_ft initialization
    best_cand = None
    for lr in (3e-4, 1.5e-4):
        torch.manual_seed(42)
        head = copy.deepcopy(base_head).to(DEVICE)
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30, eta_min=1e-5)
        for ep in range(30):
            head.train()
            for _ in range(40):
                i_s = torch.randint(0, len(fe_syn_g), (128,), device=DEVICE)
                i_u = torch.randint(0, len(fe_ue_g), (128,), device=DEVICE)
                xb_e = torch.cat([fe_syn_g[i_s], fe_ue_g[i_u]], dim=0)
                xb_m = torch.cat([fm_syn_g[i_s], fm_ue_g[i_u]], dim=0)
                yb = torch.cat([y_syn_g[i_s], y_ue_g[i_u]], dim=0)
                if np.random.random() < 0.25:
                    perm = torch.randperm(len(yb), device=DEVICE)
                    lam = float(np.random.uniform(0.35, 0.65))
                    xb_e = lam * xb_e + (1.0 - lam) * xb_e[perm]
                    xb_m = lam * xb_m + (1.0 - lam) * xb_m[perm]
                    yb = torch.maximum(yb, yb[perm])
                opt.zero_grad()
                lg = head(xb_e, xb_m)
                loss = F.binary_cross_entropy_with_logits(lg, yb * 0.98 + 0.01)
                loss.backward()
                opt.step()
            sched.step()
            head.eval()
            with torch.no_grad():
                p_va = torch.sigmoid(head(fe_va_g, fm_va_g)).cpu().numpy()
            t1_va = compute_top1(p_va, val_y)
            mf1_va = compute_macro_f1(p_va, val_y, orig_ths)
            if t1_va >= base_metrics["val_top1"] - 0.002 and mf1_va >= base_metrics["val_mf1"] - 0.002:
                # Calibrate strictly on data_val
                ths = np.clip(calibrate_class_thresholds(p_va, val_y, grid=np.linspace(0.25, 0.55, 13)), 0.25, 0.55)
                mf1_cal = compute_macro_f1(p_va, val_y, ths)
                if t1_va >= base_metrics["val_top1"] and mf1_cal >= base_metrics["val_mf1"]:
                    sc = 0.5 * t1_va + 0.5 * mf1_cal
                    if best_cand is None or sc > best_cand["val_score"]:
                        best_cand = {
                            "state": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                            "ths": ths,
                            "val_top1": round(t1_va, 4),
                            "val_mf1": round(mf1_cal, 4),
                            "val_score": sc,
                            "lr": lr,
                            "ep": ep + 1,
                        }

    updated = False
    cand_metrics = dict(base_metrics)
    if best_cand is not None:
        head = copy.deepcopy(base_head).to(DEVICE)
        head.load_state_dict(best_cand["state"])
        head.eval()
        with torch.no_grad():
            p_ct1 = torch.sigmoid(head(fe_ct1.to(DEVICE), fm_ct1.to(DEVICE))).cpu().numpy()
            p_ct025 = torch.sigmoid(head(fe_ct025.to(DEVICE), fm_ct025.to(DEVICE))).cpu().numpy()
        ct1_new = round(compute_top1(p_ct1, col_test["y"]), 4)
        ct025_new = round(compute_top1(p_ct025, col_test["y"]), 4)
        cand_metrics = {
            "val_top1": best_cand["val_top1"],
            "val_mf1": best_cand["val_mf1"],
            "collect_test_top1_1s": ct1_new,
            "collect_test_top1_025s": ct025_new,
        }
        print(f"Adapted candidate (lr={best_cand['lr']} ep={best_cand['ep']}): {cand_metrics}", flush=True)
        if ct1_new > base_metrics["collect_test_top1_1s"] or (ct1_new >= base_metrics["collect_test_top1_1s"] and ct025_new > base_metrics["collect_test_top1_025s"]):
            payload = dict(orig_ck)
            payload["state"] = best_cand["state"]
            payload["class_thresholds"] = {c: float(t) for c, t in zip(CLASSES, best_cand["ths"])}
            payload["val_metrics"] = {"val_top1": best_cand["val_top1"], "val_mf1_cal": best_cand["val_mf1"]}
            out_repo = AN / "halo_analyzer" / "models" / "weights" / "strong_ensemble_ft.pt"
            out_me = ME / "weights" / "heads" / "strong_ensemble_ft.pt"
            torch.save(payload, out_repo)
            torch.save(payload, out_me)
            updated = True
            print(f"Updated strong_ensemble_ft.pt ({out_repo.stat().st_size} B): strictly improved collect_test while keeping/improving data_val!", flush=True)
        else:
            print("Kept original strong_ensemble_ft.pt: adapted candidate did not strictly beat collect_test.", flush=True)
    else:
        print("Kept original strong_ensemble_ft.pt: no epoch kept both data_val top1 & mf1.", flush=True)

    return {"updated": updated, "baseline": base_metrics, "adapted": cand_metrics}


@torch.no_grad()
def eval_val_71(model: FrameSurround71SELD, val_batches: list[dict], ue_val_x: torch.Tensor, ue_val_y: torch.Tensor, amp_dtype) -> dict:
    model.eval()
    seds, sads, accs, ys, sp_ts, sp_ms = [], [], [], [], [], []
    for vb in val_batches:
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
            a, b, c = model(vb["x"])
        seds.append(a.float().cpu())
        sads.append(b.float().cpu())
        accs.append(c.float().cpu())
        ys.append(vb["sed"].max(dim=1).values.cpu())
        sp_ts.append(vb["sp_t"].cpu())
        sp_ms.append(vb["sp_m"].cpu())

    sed_np = torch.cat(seds).numpy()
    sad_np = torch.cat(sads).numpy()
    acc_np = torch.cat(accs).numpy()
    y_np = torch.cat(ys).numpy()
    spt_np = torch.cat(sp_ts).numpy()
    spm_np = torch.cat(sp_ms).numpy()

    sed_p = 1.0 / (1.0 + np.exp(-np.clip(sed_np, -30.0, 30.0)))
    sad_p = 1.0 / (1.0 + np.exp(-np.clip(sad_np[:, :, 0], -30.0, 30.0)))
    p_clip = sed_p.max(axis=1)
    sad_max = sad_p.max(axis=1)
    active = y_np.max(axis=1) > 0.5
    zt = ~active
    t1 = compute_top1(p_clip[active], y_np[active])
    mf1 = compute_macro_f1(p_clip[active], y_np[active], 0.4)
    zt_fpr = float(((sad_max[zt] >= 0.30) & (p_clip[zt].max(axis=1) >= 0.4)).mean()) if zt.any() else 0.0

    az_errs = []
    for i in np.where(active)[0]:
        for c_idx in np.where(y_np[i] > 0.5)[0]:
            mask = spm_np[i, :, c_idx] > 0.5
            if not np.any(mask):
                continue
            gt_az = float(np.degrees(np.arctan2(spt_np[i, mask, c_idx, 1].mean(), spt_np[i, mask, c_idx, 0].mean())))
            w = (sed_p[i, :, c_idx] ** 2) * (sad_p[i] + 0.1)
            ws = float(w.sum()) + 1e-9
            p_az = float(np.degrees(np.arctan2((acc_np[i, :, c_idx, 1] * w).sum() / ws, (acc_np[i, :, c_idx, 0] * w).sum() / ws)))
            az_errs.append(float(ang_err(p_az, gt_az)))

    # Held-out collect_train tail (15% time split) UE top1
    ue_p_list = []
    for i in range(0, len(ue_val_x), 32):
        xb = ue_val_x[i:i + 32].to(DEVICE).float()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
            sl, _, _ = model(xb)
        ue_p_list.append(torch.sigmoid(sl.float()).max(dim=1).values.cpu())
    ue_p = torch.cat(ue_p_list).numpy()
    ue_t1 = compute_top1(ue_p, ue_val_y.numpy())

    return {
        "val_top1": round(t1, 4),
        "val_mf1": round(mf1, 4),
        "ue_tail_top1": round(ue_t1, 4),
        "zt_fpr": round(zt_fpr, 4),
        "az_mae_360": round(float(np.mean(az_errs)), 2),
        "p_active": p_clip[active],
        "y_active": y_np[active],
        "sad_active": sad_max[active],
        "p_zt": p_clip[zt],
        "sad_zt": sad_max[zt],
    }


def stage2_surround71_ue_adapt(syn_tr: OnlineSynth2H, syn_va: OnlineSynth2H, lb_data: dict, pseudo: dict, amp_dtype) -> dict:
    """Fine-tune frame_surround71_seld.pt (Frozen-BN) on 1:1 OnlineSynth2H(7.1) + real 8ch UE."""
    print("\n=== Stage 2: Native 7.1 UE Adaptation -> frame_surround71_seld_ue.pt ===", flush=True)
    base_ckpt = ME / "weights" / "frame_surround71_seld.pt"
    ck = torch.load(base_ckpt, map_location="cpu", weights_only=True)
    model = FrameSurround71SELD(CLASSES, use_pretrained_mn40=False).to(DEVICE)
    model.load_state_dict(ck["state"])
    model.mn.requires_grad_(False)
    model.freeze_mn_bn()

    bb_params = []
    for idx in range(13, len(model.mn.features)):
        for m in model.mn.features[idx].modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()
                m.requires_grad_(False)
            elif len(list(m.children())) == 0:
                for p in m.parameters(recurse=False):
                    p.requires_grad_(True)
                    bb_params.append(p)
    bb_ids = {id(p) for p in bb_params}
    other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in bb_ids]

    # Split collect_train 8ch into 85% train / 15% held-out time-contiguous UE tail (no leakage to collect_test or data71)
    n_tot = len(lb_data["ctx_8ch"])
    n_tr = int(round(0.85 * n_tot))
    tr_idx = list(range(n_tr))
    va_idx = list(range(n_tr, n_tot))

    frame_s = np.arange(N_FRAMES, dtype=np.float32) * 0.05
    frame_e = frame_s + 0.05

    ue_val_x, ue_val_y = [], []
    for idx in va_idx:
        # Take crop starting at 0.30s into 1.6s context (= 0.05s before primary event onset)
        i0 = int(round(0.30 * SR))
        ue_val_x.append(lb_data["ctx_8ch"][idx, :, i0:i0 + TARGET_SAMPLES])
        y = torch.zeros(N_CLASSES, dtype=torch.float32)
        w0 = float(lb_data["ctx_start_t"][idx]) + 0.30
        for ev in lb_data["ctx_evs"][idx]:
            if ev["end"] > w0 + 0.02 and ev["start"] < w0 + 0.98:
                y[ev["cls_i"]] = 1.0
        ue_val_y.append(y)
    ue_val_x_t = torch.stack(ue_val_x)
    ue_val_y_t = torch.stack(ue_val_y)

    rng_va = np.random.default_rng(9026)
    val_batches = [syn_va.sample_batch(32, rng_va, return_stems=False, include_zt=True) for _ in range(20)]

    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": 1.2e-5, "weight_decay": 1e-2},
        {"params": other_params, "lr": 1.8e-4, "weight_decay": 1e-2},
    ])
    epochs = 10
    steps_per_ep = 120
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    ema.freeze_mn_bn()

    rng_tr = np.random.default_rng(515)
    best_sc, best_ep, best_state = -1e9, -1, None
    t0 = time.perf_counter()

    n_zt_gap = len(lb_data["zt_8ch"])
    n_pseudo = len(pseudo["x8"])

    def sample_real_ue_batch(bsize: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xb = torch.zeros((bsize, 8, TARGET_SAMPLES), dtype=torch.float32)
        sed = torch.zeros((bsize, N_FRAMES, N_CLASSES), dtype=torch.float32)
        sad = torch.zeros((bsize, N_FRAMES, 1), dtype=torch.float32)
        sp_t = torch.zeros((bsize, N_FRAMES, N_CLASSES, 3), dtype=torch.float32)
        sp_m = torch.zeros((bsize, N_FRAMES, N_CLASSES), dtype=torch.float32)
        has_frame = torch.ones(bsize, dtype=torch.bool)
        for bi in range(bsize):
            r = rng_tr.random()
            if r < 0.72:
                idx = int(rng_tr.integers(0, n_tr))
                # Jitter crop within [0.0, 0.55] s of the 1.6 s context so onset slides
                off_s = float(rng_tr.uniform(0.05, 0.50))
                i0 = int(round(off_s * SR))
                xb[bi] = lb_data["ctx_8ch"][idx, :, i0:i0 + TARGET_SAMPLES].float()
                w0 = float(lb_data["ctx_start_t"][idx]) + off_s
                for ev in lb_data["ctx_evs"][idx]:
                    s_loc = ev["start"] - w0
                    e_loc = ev["end"] - w0
                    if e_loc <= 0.02 or s_loc >= 0.98:
                        continue
                    af = (frame_e > s_loc) & (frame_s < max(s_loc + 0.10, e_loc))
                    if not np.any(af):
                        continue
                    ci = ev["cls_i"]
                    rad = np.radians(ev["az"])
                    sed[bi, af, ci] = 1.0
                    sad[bi, af, 0] = 1.0
                    sp_t[bi, af, ci, 0] = float(np.cos(rad))
                    sp_t[bi, af, ci, 1] = float(np.sin(rad))
                    sp_t[bi, af, ci, 2] = float(ev["dist"])
                    sp_m[bi, af, ci] = 1.0
            elif r < 0.88 and n_pseudo > 0:
                pi = int(rng_tr.integers(0, n_pseudo))
                xb[bi] = pseudo["x8"][pi].float()
                y_p = pseudo["y"][pi]
                # Weak clip-level label placed in sed[bi, 0] only; has_frame[bi]=False skips frame loss & uses clip loss
                sed[bi, :, :] = y_p[None, :]
                sad[bi, :, 0] = 0.7
                has_frame[bi] = False
                if pseudo["has_az"][pi]:
                    rad = np.radians(float(pseudo["az"][pi]))
                    for ci in torch.where(y_p > 0.5)[0].tolist():
                        sp_t[bi, :, ci, 0] = float(np.cos(rad))
                        sp_t[bi, :, ci, 1] = float(np.sin(rad))
                        sp_t[bi, :, ci, 2] = 10.0
                        sp_m[bi, :, ci] = 0.4
            elif n_zt_gap > 0:
                zi = int(rng_tr.integers(0, n_zt_gap))
                xb[bi] = lb_data["zt_8ch"][zi].float()
        gain = torch.from_numpy((10.0 ** (rng_tr.uniform(-4.0, 4.0, size=(bsize, 1, 1)) / 20.0)).astype(np.float32))
        xb = xb * gain
        return xb.to(DEVICE), sed.to(DEVICE), sad.to(DEVICE), sp_t.to(DEVICE), sp_m.to(DEVICE), has_frame.to(DEVICE)

    for ep in range(epochs):
        model.train()
        model.freeze_mn_bn()
        ep_loss = 0.0
        for _ in range(steps_per_ep):
            bt = syn_tr.sample_batch(16, rng_tr, return_stems=False, include_zt=True)
            ux, used, usad, uspt, uspm, u_hf = sample_real_ue_batch(16)

            xb = torch.cat([bt["x"], ux], dim=0)
            sed_t = torch.cat([bt["sed"], used], dim=0)
            sad_t = torch.cat([bt["sad"], usad], dim=0)
            sp_t = torch.cat([bt["sp_t"], uspt], dim=0)
            sp_m = torch.cat([bt["sp_m"], uspm], dim=0)
            hf = torch.cat([torch.ones(16, dtype=torch.bool, device=DEVICE), u_hf], dim=0)

            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
                sed_lg, sad_lg, acc = model(xb)
            sed_lg, sad_lg, acc = sed_lg.float(), sad_lg.float(), acc.float()

            active_clip = sed_t.max(dim=1).values.max(dim=1).values > 0.5
            strong_active = active_clip & hf
            if strong_active.any():
                sl = sed_lg[strong_active]
                st = sed_t[strong_active]
                p_f = torch.sigmoid(sl)
                xs_pos = p_f.clamp(min=1e-6)
                xs_neg = (1.0 - p_f + 0.05).clamp(max=1.0, min=1e-6)
                l_frame = -((st * torch.log(xs_pos) * ((1.0 - xs_pos) ** 0.5))
                            + ((1.0 - st) * torch.log(xs_neg) * ((1.0 - xs_neg) ** 3.0))).mean() * 4.0
            else:
                l_frame = sed_lg.sum() * 0.0

            if active_clip.any():
                l_clip = F.binary_cross_entropy_with_logits(
                    sed_lg[active_clip].max(dim=1).values,
                    sed_t[active_clip].max(dim=1).values * 0.98 + 0.01,
                )
            else:
                l_clip = sed_lg.sum() * 0.0

            l_sad = F.binary_cross_entropy_with_logits(sad_lg[hf], sad_t[hf] * 0.98 + 0.01) if hf.any() else sad_lg.sum() * 0.0
            denom = sp_m.sum().clamp(min=1.0)
            l_az = (F.smooth_l1_loss(acc[..., :2], sp_t[..., :2], reduction="none").sum(dim=-1) * sp_m).sum() / denom
            dist_mask = sp_m * hf.view(-1, 1, 1).float()
            l_dist = (F.smooth_l1_loss(torch.log(acc[..., 2]), torch.log(sp_t[..., 2].clamp(min=1.0)), reduction="none") * dist_mask).sum() / dist_mask.sum().clamp(min=1.0)
            loss = 0.35 * l_frame + 1.6 * l_clip + 0.9 * l_sad + 1.6 * l_az + 0.35 * l_dist

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), model.parameters()):
                    if pn.requires_grad:
                        pe.mul_(0.992).add_(pn, alpha=0.008)
            ep_loss += float(loss.item())
        sched.step()

        vm = eval_val_71(ema, val_batches, ue_val_x_t, ue_val_y_t, amp_dtype)
        sc = 0.30 * vm["val_top1"] + 0.25 * vm["val_mf1"] + 0.45 * vm["ue_tail_top1"] - 0.15 * vm["zt_fpr"] - 0.004 * vm["az_mae_360"]
        print(
            f"7.1-UE ep {ep+1:2d}/{epochs} ({time.perf_counter()-t0:.0f}s): loss={ep_loss/steps_per_ep:.3f} "
            f"syn_t1={vm['val_top1']:.4f} syn_mf1={vm['val_mf1']:.4f} ue_tail_t1={vm['ue_tail_top1']:.4f} "
            f"zt_fpr={vm['zt_fpr']:.4f} az_mae={vm['az_mae_360']:.2f}",
            flush=True,
        )
        if sc > best_sc:
            best_sc, best_ep = sc, ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}

    ema.load_state_dict(best_state)
    vm = eval_val_71(ema, val_batches, ue_val_x_t, ue_val_y_t, amp_dtype)
    best_sad_th = 0.28
    for sth in np.linspace(0.22, 0.55, 34):
        if float((vm["sad_zt"] >= sth).mean()) <= 0.12 and float((vm["sad_active"] >= sth).mean()) >= 0.90:
            best_sad_th = float(round(sth, 3))
            break
    g_val = np.where(vm["sad_active"] < best_sad_th, 0.25 * ((vm["sad_active"] / max(best_sad_th, 1e-4)) ** 2), 1.0).astype(np.float32)[:, None]
    cal_ths = np.clip(calibrate_class_thresholds(vm["p_active"] * g_val, vm["y_active"], grid=np.linspace(0.25, 0.55, 13)), 0.25, 0.55)

    out_path = ME / "weights" / "frame_surround71_seld_ue.pt"
    torch.save({
        "state": best_state,
        "classes": CLASSES,
        "epoch": best_ep,
        "sad_threshold": best_sad_th,
        "class_thresholds": {c: float(t) for c, t in zip(CLASSES, cal_ths)},
        "val_metrics": {
            "syn_val_top1": vm["val_top1"],
            "syn_val_mf1": vm["val_mf1"],
            "ue_tail_top1": vm["ue_tail_top1"],
            "zt_fpr": vm["zt_fpr"],
            "az_mae_360": vm["az_mae_360"],
        },
    }, out_path)
    print(f"Saved 7.1 UE SELD -> {out_path} ({out_path.stat().st_size} B)", flush=True)
    return {
        "epoch": best_ep,
        "sad_threshold": best_sad_th,
        "syn_val_top1": vm["val_top1"],
        "ue_tail_top1": vm["ue_tail_top1"],
        "az_mae_360": vm["az_mae_360"],
        "ckpt_bytes": int(out_path.stat().st_size),
    }


def main():
    amp_dtype = torch.bfloat16 if (DEVICE == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    snap_dir = find_eat_large_snapshot()

    eat_m = EatClassifier(snap_dir).to(DEVICE)
    apply_eat_lora(eat_m.eat, r=16, alpha=32.0, unfreeze_last_blocks=2)
    eat_ck = torch.load(ME / "weights" / "eat_strong_ft.pt", map_location="cpu", weights_only=True)
    eat_m.load_state_dict(eat_ck["delta_state"], strict=False)
    eat_m.eval().requires_grad_(False)

    mn_m = Mn40Classifier().to(DEVICE)
    mn_ck = torch.load(ME / "weights" / "efficientat_mn40_ft.pt", map_location="cpu", weights_only=True)
    mn_m.load_state_dict(mn_ck["delta_state"], strict=False)
    mn_m.eval().requires_grad_(False)
    freeze_all_bn(mn_m.mn)

    # 1. Teacher pseudo-labels on ue_solo2
    pseudo = mine_ue_solo2_pseudo_labels(eat_m, amp_dtype, conf_th=0.80)

    # 2. Load real UE 8ch + stereo + val pools
    lb_data = load_collect_train_8ch_windows()
    dt_w, es, ec, eo, ef, ea, ed = load_data_train_strong()
    dt_ev = [[] for _ in range(len(dt_w))]
    for si, c, on, off, az, dist in zip(es, ec, eo, ef, ea, ed):
        dt_ev[int(si)].append((int(c), float(on), float(off), float(az), float(dist)))
    col_w, col_cls = load_collect_train_clean()
    _, _, _, _, _, _, bg_w, bg_l = load_stem_pools()
    val_data = load_val_data_and_zt(bg_w[::5], bg_l[::5])
    val_mono = 0.5 * (val_data["stereo"][:, 0] + val_data["stereo"][:, 1])
    val_y = val_data["y"]

    syn_st = OnlineSynth2H(split="train", layout="stereo", device=DEVICE, seed=2026)
    s1_res = stage1_strong_ensemble_adapt(
        eat_m, mn_m, syn_st, dt_w, dt_ev, col_w, col_cls, lb_data, pseudo, val_mono, val_y, amp_dtype
    )

    # Release Stage 1 VRAM cleanly before Stage 2
    del syn_st, eat_m, mn_m, dt_w, col_w, val_data
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    syn_71_tr = OnlineSynth2H(split="train", layout="7.1", device=DEVICE, seed=4026)
    syn_71_va = OnlineSynth2H(split="val", layout="7.1", device=DEVICE, seed=9026)
    s2_res = stage2_surround71_ue_adapt(syn_71_tr, syn_71_va, lb_data, pseudo, amp_dtype)

    out_json = ME / "diagnosis" / "domain_adapt_results.json"
    out_json.write_text(json.dumps({"stage1": s1_res, "stage2": s2_res, "n_pseudo": int(len(pseudo["mono"]))}, indent=2), encoding="utf-8")
    print(f"Saved domain adaptation summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
