"""M3: Train Native 7.1 (8ch) Frame-Level 360-deg SELD (`frame_surround71_seld`).

CRITICAL ZERO LEAKAGE (`data71` purity):
  - `HaloOverlay/training/data71` was generated from SoundTestSetup (`catalog="test"`).
  - Therefore this script trains STRICTLY on `OnlineSynth2H(split="train", layout="7.1")`
    (using ONLY `train_sfx split=="train"` + 80% `esc50_bg` at 2.0 h/epoch = 7,200 s/epoch).
  - NEVER touches `collect_train`, `data_train`, `SoundTestSetup`, `data71`, or `split=="test"`.
  - Validates and calibrates (`sad_threshold` + `[0.25, 0.55]` `class_thresholds`) STRICTLY on
    `OnlineSynth2H(split="val", layout="7.1")` (1,200 held-out val scenes incl. 15% Zero-Target).

Saves:
  HaloOverlay/training/weights/frame_surround71_seld.pt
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

ROOT = Path(__file__).resolve().parents[3]
ME = ROOT / "HaloOverlay" / "training"
AN = ROOT / "HaloOverlay" / "analyzer"
os.environ.setdefault("HF_HOME", str(ME / "hf-cache"))

sys.path.insert(0, str(AN))
sys.path.insert(0, str(ME))
sys.path.insert(0, str(ME / "diagnosis"))

from adapters._common import CLASSES  # noqa: E402
from eval_gpu_classifier import calibrate_class_thresholds, compute_macro_f1, compute_top1  # noqa: E402
from evaluate import ang_err  # noqa: E402
from halo_analyzer.models.frame_surround71_seld import FrameSurround71SELD  # noqa: E402
from online_synth_2h import OnlineSynth2H  # noqa: E402

N_CLASSES = len(CLASSES)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def gate_vec(sad_arr: np.ndarray, sad_th: float) -> np.ndarray:
    return np.where(sad_arr < sad_th, 0.25 * ((sad_arr / max(sad_th, 1e-4)) ** 2), 1.0).astype(np.float32)


@torch.no_grad()
def evaluate_val_71(model: FrameSurround71SELD, val_batches: list[dict], amp_dtype) -> dict:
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

    # 360-deg azimuth MAE & distance MAE on active cells
    az_errs, dist_errs = [], []
    for i in np.where(active)[0]:
        for c_idx in np.where(y_np[i] > 0.5)[0]:
            mask = spm_np[i, :, c_idx] > 0.5
            if not np.any(mask):
                continue
            gt_x = float(spt_np[i, mask, c_idx, 0].mean())
            gt_y = float(spt_np[i, mask, c_idx, 1].mean())
            gt_d = float(spt_np[i, mask, c_idx, 2].mean())
            gt_az = float(np.degrees(np.arctan2(gt_y, gt_x)))

            w = (sed_p[i, :, c_idx] ** 2) * (sad_p[i] + 0.1)
            ws = float(w.sum()) + 1e-9
            px = float((acc_np[i, :, c_idx, 0] * w).sum() / ws)
            py = float((acc_np[i, :, c_idx, 1] * w).sum() / ws)
            pd_m = float((acc_np[i, :, c_idx, 2] * w).sum() / ws)
            p_az = float(np.degrees(np.arctan2(py, px)))
            az_errs.append(float(ang_err(p_az, gt_az)))
            dist_errs.append(abs(pd_m - gt_d))

    return {
        "val_top1": round(t1, 4),
        "val_mf1": round(mf1, 4),
        "zt_fpr": round(zt_fpr, 4),
        "az_mae_360": round(float(np.mean(az_errs)), 2),
        "dist_mae": round(float(np.mean(dist_errs)), 2),
        "p_active": p_clip[active],
        "y_active": y_np[active],
        "sad_active": sad_max[active],
        "p_zt": p_clip[zt],
        "sad_zt": sad_max[zt],
    }


def main():
    torch.manual_seed(0)
    syn_tr = OnlineSynth2H(split="train", layout="7.1", device=DEVICE, seed=3026)
    syn_va = OnlineSynth2H(split="val", layout="7.1", device=DEVICE, seed=9026)

    # Fixed 1,200 val scenes (38 x 32 = 1,216) strictly from train_sfx val + held-out esc50_bg
    rng_va = np.random.default_rng(9026)
    val_batches = [syn_va.sample_batch(32, rng_va, return_stems=False, include_zt=True) for _ in range(38)]
    print(f"Prepared 7.1 leak-free online synth: train_pool={len(syn_tr.wavs_gpu)}, val_scenes={38*32}", flush=True)

    model = FrameSurround71SELD(CLASSES, use_pretrained_mn40=True).to(DEVICE)
    model.mn.requires_grad_(False)
    model.freeze_mn_bn()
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
    bb_ids = {id(p) for p in bb_params}
    other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in bb_ids]
    print(f"Trainable params: mn40_ft={sum(p.numel() for p in bb_params):,}, spatial+neck+heads={sum(p.numel() for p in other_params):,}", flush=True)

    epochs = 16
    steps_per_ep = 225  # 225 * 32 = 7,200 s (2.0 h/epoch)
    batch_size = 32
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": 2.5e-5, "weight_decay": 1e-2},
        {"params": other_params, "lr": 5e-4, "weight_decay": 1e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    amp_dtype = torch.bfloat16 if (DEVICE == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    ema.freeze_mn_bn()

    rng_tr = np.random.default_rng(42)
    best_sc, best_ep, best_state = -1e9, -1, None
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        model.freeze_mn_bn()
        ep_loss = 0.0
        for _ in range(steps_per_ep):
            bt = syn_tr.sample_batch(batch_size, rng_tr, return_stems=False, include_zt=True)
            xb, sed_t, sad_t, sp_t, sp_m = bt["x"], bt["sed"], bt["sad"], bt["sp_t"], bt["sp_m"]
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
                sed_lg, sad_lg, acc = model(xb)
            sed_lg, sad_lg, acc = sed_lg.float(), sad_lg.float(), acc.float()

            active_clip = sad_t.max(dim=1).values[:, 0] > 0.5
            if active_clip.any():
                sl = sed_lg[active_clip]
                st = sed_t[active_clip]
                p_f = torch.sigmoid(sl)
                xs_pos = p_f.clamp(min=1e-6)
                xs_neg = (1.0 - p_f + 0.05).clamp(max=1.0, min=1e-6)
                l_frame = -((st * torch.log(xs_pos) * ((1.0 - xs_pos) ** 0.5))
                            + ((1.0 - st) * torch.log(xs_neg) * ((1.0 - xs_neg) ** 3.0))).mean() * 4.0
                l_clip = F.binary_cross_entropy_with_logits(sl.max(dim=1).values, st.max(dim=1).values * 0.98 + 0.01)
            else:
                l_frame = sed_lg.sum() * 0.0
                l_clip = sed_lg.sum() * 0.0
            l_sad = F.binary_cross_entropy_with_logits(sad_lg, sad_t * 0.98 + 0.01)

            denom = sp_m.sum().clamp(min=1.0)
            l_az = (F.smooth_l1_loss(acc[..., :2], sp_t[..., :2], reduction="none").sum(dim=-1) * sp_m).sum() / denom
            l_dist = (F.smooth_l1_loss(torch.log(acc[..., 2]), torch.log(sp_t[..., 2].clamp(min=1.0)), reduction="none") * sp_m).sum() / denom
            loss = 0.35 * l_frame + 1.6 * l_clip + 0.9 * l_sad + 1.6 * l_az + 0.35 * l_dist

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), model.parameters()):
                    if pn.requires_grad:
                        pe.mul_(0.994).add_(pn, alpha=0.006)
            ep_loss += float(loss.item())
        sched.step()

        if (ep + 1) % 2 == 0 or ep == 0 or ep == epochs - 1:
            vm = evaluate_val_71(ema, val_batches, amp_dtype)
            sc = 0.45 * vm["val_top1"] + 0.45 * vm["val_mf1"] - 0.15 * vm["zt_fpr"] - 0.004 * vm["az_mae_360"]
            print(
                f"7.1 ep {ep+1:2d}/{epochs} ({time.perf_counter()-t0:.0f}s): loss={ep_loss/steps_per_ep:.3f} "
                f"val_top1={vm['val_top1']:.4f} val_mf1={vm['val_mf1']:.4f} zt_fpr={vm['zt_fpr']:.4f} "
                f"az_mae_360={vm['az_mae_360']:.2f} dist_mae={vm['dist_mae']:.2f} score={sc:.4f}",
                flush=True,
            )
            if sc > best_sc:
                best_sc, best_ep = sc, ep + 1
                best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}

    ema.load_state_dict(best_state)
    vm = evaluate_val_71(ema, val_batches, amp_dtype)

    # Calibrate single-gate sad_threshold & [0.25, 0.55] thresholds strictly on val_batches
    best_sad_th = 0.28
    for sth in np.linspace(0.22, 0.55, 34):
        val_rec = float((vm["sad_active"] >= sth).mean())
        zt_pass = float((vm["sad_zt"] >= sth).mean())
        if zt_pass <= 0.12 and val_rec >= 0.90:
            best_sad_th = float(round(sth, 3))
            break
    g_val = gate_vec(vm["sad_active"], best_sad_th)[:, None]
    g_zt = gate_vec(vm["sad_zt"], best_sad_th)[:, None]
    cal_ths = np.clip(calibrate_class_thresholds(vm["p_active"] * g_val, vm["y_active"], grid=np.linspace(0.25, 0.55, 13)), 0.25, 0.55)
    cal_mf1 = compute_macro_f1(vm["p_active"] * g_val, vm["y_active"], cal_ths)
    cal_zt_fpr = float(((vm["p_zt"] * g_zt) >= cal_ths).any(axis=1).mean())

    print(f"Calibrated 7.1 (ep={best_ep}): sad_th={best_sad_th:.3f}, val_top1={vm['val_top1']:.4f}, val_mf1_cal={cal_mf1:.4f}, zt_fpr_cal={cal_zt_fpr:.4f}", flush=True)
    out_path = ME / "weights" / "frame_surround71_seld.pt"
    torch.save({
        "state": best_state,
        "classes": CLASSES,
        "epoch": best_ep,
        "sad_threshold": best_sad_th,
        "class_thresholds": {c: float(t) for c, t in zip(CLASSES, cal_ths)},
        "val_metrics": {
            "val_top1": vm["val_top1"],
            "val_mf1_cal": round(cal_mf1, 4),
            "zt_fpr_cal": round(cal_zt_fpr, 4),
            "az_mae_360": vm["az_mae_360"],
            "dist_mae": vm["dist_mae"],
        },
    }, out_path)
    print(f"Saved 7.1 SELD -> {out_path} ({out_path.stat().st_size} B)", flush=True)


if __name__ == "__main__":
    main()
