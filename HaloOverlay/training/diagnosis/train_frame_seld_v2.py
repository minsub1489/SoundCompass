"""P2 #6: Train Stereo Frame-SELD v2 (`frame_stereo_seld_v2`).

Architecture:
  - Frozen-BN EfficientAT `mn40_as_ext` (`efficientat_mn40_ft.pt` init + `sem_head` anchor)
  - 6-ch `StereoSpatialExtractor` + FDY-ResNet
  - Residual BiGRU + 2-layer fused-SDPA MHSA (`_MHSABlock`)

Training mix (batch=32):
  - 14/32 (44%) OnlineSynth2H(split="train", layout="stereo", include_zt=True)
  -  9/32 (28%) data_train stereo 2s crops (exact onset/offset/az/dist)
  -  9/32 (28%) Real UE stereo (collect_train clean45 panned + surround71/collect_train
                 7.1->stereo downmix w/ exact frame labels & ZT gaps + ue_solo2 >=0.80 pseudo-labels)

Calibration & checkpoint selection strictly on `data_val` (1,200) + `zt_val` (176).
Saves: `HaloOverlay/training/weights/frame_stereo_seld_v2.pt`
"""
import copy
import gc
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
from evaluate import ang_err, fold_front  # noqa: E402
from halo_analyzer.models.eat_backbone import apply_eat_lora  # noqa: E402
from halo_analyzer.models.frame_stereo_seld import N_FRAMES, SR, TARGET_SAMPLES  # noqa: E402
from halo_analyzer.models.frame_stereo_seld_v2 import FrameStereoSELDV2  # noqa: E402
from online_synth_2h import OnlineSynth2H  # noqa: E402
from train_2026_frame_seld import (  # noqa: E402
    load_collect_train_clean,
    load_data_train_strong,
    load_val_data_and_zt,
)
from train_domain_adapt import (  # noqa: E402
    load_collect_train_8ch_windows,
    mine_ue_solo2_pseudo_labels,
)
from train_neural_separator import load_stem_pools  # noqa: E402
from train_strong_backbone import EatClassifier, find_eat_large_snapshot  # noqa: E402

N_CLASSES = len(CLASSES)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def fold_71_to_stereo_torch(x8: torch.Tensor) -> torch.Tensor:
    """Fold (..., 8, N) 7.1 surround to (..., 2, N) ITU stereo (L, R)."""
    left = x8[..., 0, :] + 0.7071 * x8[..., 2, :] + 0.7071 * x8[..., 6, :] + 0.5 * x8[..., 4, :]
    right = x8[..., 1, :] + 0.7071 * x8[..., 2, :] + 0.7071 * x8[..., 7, :] + 0.5 * x8[..., 5, :]
    return torch.stack([left, right], dim=-2) * 0.75


def gate_vec(sad_arr: np.ndarray, sad_th: float) -> np.ndarray:
    return np.where(sad_arr < sad_th, 0.25 * ((sad_arr / max(sad_th, 1e-4)) ** 2), 1.0).astype(np.float32)


@torch.no_grad()
def evaluate_val_v2(model: FrameStereoSELDV2, val_data: dict, amp_dtype) -> dict:
    model.eval()
    st_val = val_data["stereo"]
    seds, sads, accs = [], [], []
    for i in range(0, len(st_val), 64):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
            a, b, c = model(st_val[i:i + 64].to(DEVICE))
        seds.append(a.float().cpu())
        sads.append(b.float().cpu())
        accs.append(c.float().cpu())
    sed_np = torch.cat(seds).numpy()
    sad_np = torch.cat(sads).numpy()
    acc_np = torch.cat(accs).numpy()

    zt_st = val_data["zt_stereo"]
    zt_seds, zt_sads = [], []
    for i in range(0, len(zt_st), 64):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
            a, b, _ = model(zt_st[i:i + 64].to(DEVICE))
        zt_seds.append(a.float().cpu())
        zt_sads.append(b.float().cpu())
    zt_sed = torch.cat(zt_seds).numpy()
    zt_sad = torch.cat(zt_sads).numpy()

    def raw_probs(sd, sa):
        sp = 1.0 / (1.0 + np.exp(-np.clip(sd, -30.0, 30.0)))
        sap = 1.0 / (1.0 + np.exp(-np.clip(sa[:, :, 0], -30.0, 30.0)))
        return sp.max(axis=1), sap.max(axis=1)

    p_val, sad_val = raw_probs(sed_np, sad_np)
    p_zt, sad_zt = raw_probs(zt_sed, zt_sad)
    g_val = gate_vec(sad_val, 0.35)[:, None]
    g_zt = gate_vec(sad_zt, 0.35)[:, None]
    t1 = compute_top1(p_val * g_val, val_data["y"])
    mf1 = compute_macro_f1(p_val * g_val, val_data["y"], 0.4)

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

    zt_fpr = float(((sad_zt >= 0.35) & ((p_zt * g_zt).max(axis=1) >= 0.4)).mean())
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
    torch.manual_seed(0)
    amp_dtype = torch.bfloat16 if (DEVICE == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    # 1. Mine ue_solo2 Teacher pseudo-labels, then free EAT-large VRAM
    snap_dir = find_eat_large_snapshot()
    eat_m = EatClassifier(snap_dir).to(DEVICE)
    apply_eat_lora(eat_m.eat, r=16, alpha=32.0, unfreeze_last_blocks=2)
    eat_ck = torch.load(ME / "weights" / "eat_strong_ft.pt", map_location="cpu", weights_only=True)
    eat_m.load_state_dict(eat_ck["delta_state"], strict=False)
    pseudo = mine_ue_solo2_pseudo_labels(eat_m, amp_dtype, conf_th=0.80)
    pseudo_st = fold_71_to_stereo_torch(pseudo["x8"].float()) if len(pseudo["x8"]) > 0 else torch.zeros((0, 2, TARGET_SAMPLES))
    del eat_m, eat_ck
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # 2. Load datasets
    dt_w, es, ec, eo, ef, ea, ed = load_data_train_strong()
    dt_ev = [[] for _ in range(len(dt_w))]
    for si, c, on, off, az, dist in zip(es, ec, eo, ef, ea, ed):
        dt_ev[int(si)].append((int(c), float(on), float(off), float(az), float(dist)))
    col_w, col_cls = load_collect_train_clean()
    lb_data = load_collect_train_8ch_windows()

    _, _, _, _, _, _, bg_w, bg_l = load_stem_pools()
    bg_va_mask = (np.arange(len(bg_w)) % 5) == 0
    val_data = load_val_data_and_zt(bg_w[bg_va_mask], bg_l[bg_va_mask])

    syn_tr = OnlineSynth2H(split="train", layout="stereo", device=DEVICE, seed=6026)
    dt_w_gpu = torch.from_numpy(dt_w).to(DEVICE)
    col_w_gpu = torch.from_numpy(col_w).to(DEVICE)

    print(
        f"Loaded SELD v2 sources: online_synth={len(syn_tr.wavs_gpu)}, data_train={len(dt_w)}, "
        f"clean45={len(col_w)}, ue_8ch_ev={len(lb_data['ctx_8ch'])}, ue_pseudo={len(pseudo_st)} | val={len(val_data['y'])}",
        flush=True,
    )

    # 3. Initialize FrameStereoSELDV2 from mn40_as_ext + efficientat_mn40_ft.pt
    model = FrameStereoSELDV2(CLASSES, use_pretrained_mn40=True).to(DEVICE)
    mn_ft_path = ME / "weights" / "efficientat_mn40_ft.pt"
    if mn_ft_path.is_file():
        md = torch.load(mn_ft_path, map_location="cpu", weights_only=True)["delta_state"]
        model.mn.load_state_dict({k.removeprefix("mn."): v for k, v in md.items() if k.startswith("mn.")}, strict=False)
        model.sem_head.load_state_dict({k.removeprefix("head."): v for k, v in md.items() if k.startswith("head.")}, strict=True)
        nn.init.zeros_(model.sed_head[-1].weight)
        nn.init.zeros_(model.sed_head[-1].bias)
        print(f"Warm-started mn40 + sem_head from {mn_ft_path} (zero-init sed_head[-1])", flush=True)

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
    bb_params.extend(list(model.sem_head.parameters()))
    bb_ids = {id(p) for p in bb_params}
    other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in bb_ids]
    print(f"Trainable params: mn40_ft+sem={sum(p.numel() for p in bb_params):,}, spatial+neck+heads={sum(p.numel() for p in other_params):,}", flush=True)

    epochs = 14
    steps_per_ep = 180
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": 1.8e-5, "weight_decay": 1e-2},
        {"params": other_params, "lr": 4.0e-4, "weight_decay": 2e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-5)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    ema.freeze_mn_bn()

    frame_s = np.arange(N_FRAMES, dtype=np.float32) * 0.05
    frame_e = frame_s + 0.05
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

    rng = np.random.default_rng(2026)
    n_dt, n_col = len(dt_w_gpu), len(col_w_gpu)
    n_lb, n_lb_zt, n_ps = len(lb_data["ctx_8ch"]), len(lb_data["zt_8ch"]), len(pseudo_st)

    def sample_dt_and_ue(b_dt: int, b_ue: int):
        b_tot = b_dt + b_ue
        xb = torch.zeros((b_tot, 2, TARGET_SAMPLES), dtype=torch.float32, device=DEVICE)
        sed = torch.zeros((b_tot, N_FRAMES, N_CLASSES), dtype=torch.float32, device=DEVICE)
        sad = torch.zeros((b_tot, N_FRAMES, 1), dtype=torch.float32, device=DEVICE)
        sp_t = torch.zeros((b_tot, N_FRAMES, N_CLASSES, 3), dtype=torch.float32, device=DEVICE)
        sp_m = torch.zeros((b_tot, N_FRAMES, N_CLASSES), dtype=torch.float32, device=DEVICE)
        hf = torch.ones(b_tot, dtype=torch.bool, device=DEVICE)

        # 1. data_train
        for bi in range(b_dt):
            si = int(rng.integers(0, n_dt))
            evs = dt_ev[si]
            t0 = float(np.clip(min(e[1] for e in evs) - 0.05 + rng.uniform(-0.20, 0.25), 0.0, 0.99))
            s0 = int(round(t0 * SR))
            xb[bi] = dt_w_gpu[si, :, s0:s0 + TARGET_SAMPLES].float()
            for cls_i, on, off, az, dist in evs:
                af = (frame_e > (on - t0)) & (frame_s < max((on - t0) + 0.10, off - t0))
                if not np.any(af):
                    continue
                rad = np.radians(az)
                sed[bi, af, cls_i] = 1.0
                sad[bi, af, 0] = 1.0
                sp_t[bi, af, cls_i, 0] = float(np.cos(rad))
                sp_t[bi, af, cls_i, 1] = float(np.sin(rad))
                sp_t[bi, af, cls_i, 2] = float(dist)
                sp_m[bi, af, cls_i] = 1.0

        # 2. Real UE stereo (clean45 + surround71/collect_train downmix + ue_solo2 pseudo + ZT gaps)
        for k in range(b_ue):
            bi = b_dt + k
            r = rng.random()
            if r < 0.42:
                ci = int(rng.integers(0, n_col))
                w = col_w_gpu[ci].float()
                on_s = float(rng.uniform(0.05, 0.45))
                on_n = int(round(on_s * SR))
                seg = w[int(0.25 * SR):]
                seg = F.pad(seg, (on_n, max(0, TARGET_SAMPLES - on_n - len(seg))))[:TARGET_SAMPLES]
                az = float(rng.uniform(-90.0, 90.0))
                dist_m = float(rng.uniform(2.0, 22.0))
                xb[bi] = place_mono_stereo(seg, az, float(10.0 ** (rng.uniform(-4.0, 4.0) / 20.0)))
                af = (frame_e > on_s) & (frame_s < min(1.0, on_s + 0.70))
                cls_i = int(col_cls[ci])
                rad = np.radians(az)
                sed[bi, af, cls_i] = 1.0
                sad[bi, af, 0] = 1.0
                sp_t[bi, af, cls_i, 0] = float(np.cos(rad))
                sp_t[bi, af, cls_i, 1] = float(np.sin(rad))
                sp_t[bi, af, cls_i, 2] = dist_m
                sp_m[bi, af, cls_i] = 1.0
            elif r < 0.80:
                li = int(rng.integers(0, n_lb))
                off_s = float(rng.uniform(0.05, 0.50))
                i0 = int(round(off_s * SR))
                st = fold_71_to_stereo_torch(lb_data["ctx_8ch"][li, :, i0:i0 + TARGET_SAMPLES].float()).to(DEVICE)
                xb[bi] = st * float(10.0 ** (rng.uniform(-3.0, 3.0) / 20.0))
                w0 = float(lb_data["ctx_start_t"][li]) + off_s
                for ev in lb_data["ctx_evs"][li]:
                    s_loc, e_loc = ev["start"] - w0, ev["end"] - w0
                    if e_loc <= 0.02 or s_loc >= 0.98:
                        continue
                    af = (frame_e > s_loc) & (frame_s < max(s_loc + 0.10, e_loc))
                    if not np.any(af):
                        continue
                    ci = ev["cls_i"]
                    rad = np.radians(float(fold_front(ev["az"])))
                    sed[bi, af, ci] = 1.0
                    sad[bi, af, 0] = 1.0
                    sp_t[bi, af, ci, 0] = float(np.cos(rad))
                    sp_t[bi, af, ci, 1] = float(np.sin(rad))
                    sp_t[bi, af, ci, 2] = float(ev["dist"])
                    sp_m[bi, af, ci] = 1.0
            elif r < 0.92 and n_ps > 0:
                pi = int(rng.integers(0, n_ps))
                xb[bi] = pseudo_st[pi].to(DEVICE) * float(10.0 ** (rng.uniform(-3.0, 3.0) / 20.0))
                y_p = pseudo["y"][pi].to(DEVICE)
                sed[bi, :, :] = y_p[None, :]
                sad[bi, :, 0] = 0.7
                hf[bi] = False
                if pseudo["has_az"][pi]:
                    rad = np.radians(float(fold_front(float(pseudo["az"][pi]))))
                    for ci in torch.where(y_p > 0.5)[0].tolist():
                        sp_t[bi, :, ci, 0] = float(np.cos(rad))
                        sp_t[bi, :, ci, 1] = float(np.sin(rad))
                        sp_t[bi, :, ci, 2] = 10.0
                        sp_m[bi, :, ci] = 0.4
            elif n_lb_zt > 0:
                zi = int(rng.integers(0, n_lb_zt))
                xb[bi] = fold_71_to_stereo_torch(lb_data["zt_8ch"][zi].float()).to(DEVICE)
        return xb, sed, sad, sp_t, sp_m, hf

    best_sc, best_ep, best_state = -1e9, -1, None
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        model.freeze_mn_bn()
        ep_loss = 0.0
        for _ in range(steps_per_ep):
            bt = syn_tr.sample_batch(14, rng, return_stems=False, include_zt=True)
            ux, used, usad, uspt, uspm, uhf = sample_dt_and_ue(9, 9)

            xb = torch.cat([bt["x"], ux], dim=0)
            sed_t = torch.cat([bt["sed"], used], dim=0)
            sad_t = torch.cat([bt["sad"], usad], dim=0)
            sp_t = torch.cat([bt["sp_t"], uspt], dim=0)
            sp_m = torch.cat([bt["sp_m"], uspm], dim=0)
            hf = torch.cat([torch.ones(14, dtype=torch.bool, device=DEVICE), uhf], dim=0)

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

            l_sad = F.binary_cross_entropy_with_logits(sad_lg[hf], sad_t[hf] * 0.98 + 0.01)
            denom = sp_m.sum().clamp(min=1.0)
            l_az = (F.smooth_l1_loss(acc[..., :2], sp_t[..., :2], reduction="none").sum(dim=-1) * sp_m).sum() / denom
            dist_mask = sp_m * hf.view(-1, 1, 1).float()
            l_dist = (F.smooth_l1_loss(torch.log(acc[..., 2]), torch.log(sp_t[..., 2].clamp(min=1.0)), reduction="none") * dist_mask).sum() / dist_mask.sum().clamp(min=1.0)
            loss = 0.25 * l_frame + 1.8 * l_clip + 1.0 * l_sad + 1.5 * l_az + 0.35 * l_dist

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
            vm = evaluate_val_v2(ema, val_data, amp_dtype)
            sc = 0.45 * vm["val_top1"] + 0.45 * vm["val_mf1"] - 0.15 * vm["zt_fpr"] - 0.004 * vm["single_az_mae"]
            print(
                f"v2 ep {ep+1:2d}/{epochs} ({time.perf_counter()-t0:.0f}s): loss={ep_loss/steps_per_ep:.3f} "
                f"val_top1={vm['val_top1']:.4f} val_mf1={vm['val_mf1']:.4f} zt_fpr={vm['zt_fpr']:.4f} "
                f"az_mae={vm['single_az_mae']:.2f} dist_mae={vm['dist_mae']:.2f}",
                flush=True,
            )
            if sc > best_sc:
                best_sc, best_ep = sc, ep + 1
                best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}

    ema.load_state_dict(best_state)
    vm = evaluate_val_v2(ema, val_data, amp_dtype)
    best_sad_th = 0.35
    for sth in np.linspace(0.25, 0.55, 31):
        if float((vm["sad_zt"] >= sth).mean()) <= 0.12 and float((vm["sad_val"] >= sth).mean()) >= 0.90:
            best_sad_th = float(round(sth, 3))
            break
    g_val = gate_vec(vm["sad_val"], best_sad_th)[:, None]
    g_zt = gate_vec(vm["sad_zt"], best_sad_th)[:, None]
    cal_ths = np.clip(calibrate_class_thresholds(vm["p_val"] * g_val, val_data["y"], grid=np.linspace(0.25, 0.55, 13)), 0.25, 0.55)
    cal_mf1 = compute_macro_f1(vm["p_val"] * g_val, val_data["y"], cal_ths)
    cal_zt_fpr = float(((vm["p_zt"] * g_zt) >= cal_ths).any(axis=1).mean())

    out_path = ME / "weights" / "frame_stereo_seld_v2.pt"
    torch.save({
        "state": best_state,
        "classes": CLASSES,
        "epoch": best_ep,
        "sad_threshold": best_sad_th,
        "class_thresholds": {c: float(t) for c, t in zip(CLASSES, cal_ths)},
        "hybrid_weight": 0.72,
        "hybrid_thresholds": {c: float(t) for c, t in zip(CLASSES, cal_ths)},
        "val_metrics": {
            "val_top1": vm["val_top1"],
            "val_mf1_cal": round(cal_mf1, 4),
            "zt_fpr_cal": round(cal_zt_fpr, 4),
            "single_az_mae": vm["single_az_mae"],
            "dist_mae": vm["dist_mae"],
        },
    }, out_path)
    print(f"Saved Stereo SELD v2 -> {out_path} ({out_path.stat().st_size} B) | sad_th={best_sad_th:.3f} val_top1={vm['val_top1']:.4f} val_mf1_cal={cal_mf1:.4f} zt_fpr={cal_zt_fpr:.4f}", flush=True)

    del syn_tr, dt_w_gpu, col_w_gpu, model, ema
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
