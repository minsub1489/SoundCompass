"""Leak-free recalibration of frame_stereo_seld & head_hybrid_seld strictly on data_val + zt_val.

Fixes over-conservative sad_threshold (0.625) and [0.75] per-class thresholds after removing
the double sed*sad multiplication in frame_stereo_seld.py. Never touches data_test2_*,
collect_test, collect_map, or model weights ("state" stays bit-for-bit identical).
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
ME = ROOT / "HaloOverlay" / "training"
AN = ROOT / "HaloOverlay" / "analyzer"
os.environ.setdefault("HF_HOME", str(ME / "hf-cache"))

sys.path.insert(0, str(AN))
sys.path.insert(0, str(ME))
sys.path.insert(0, str(ME / "diagnosis"))

from adapters._common import CLASSES  # noqa: E402
from eval_gpu_classifier import calibrate_class_thresholds, compute_macro_f1, compute_top1  # noqa: E402
from halo_analyzer.adapters import load_adapter  # noqa: E402
from halo_analyzer.models.frame_stereo_seld import Adapter as FrameSELDAdapter  # noqa: E402
from train_2026_frame_seld import load_val_data_and_zt  # noqa: E402
from train_neural_separator import load_stem_pools  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def gate_vec(sad_arr: np.ndarray, sad_th: float) -> np.ndarray:
    return np.where(sad_arr < sad_th, 0.25 * ((sad_arr / max(sad_th, 1e-4)) ** 2), 1.0).astype(np.float32)


def main():
    ckpt_path = ME / "weights" / "frame_stereo_seld.pt"
    _, _, _, _, _, _, bg_w, bg_l = load_stem_pools()
    bg_va_mask = (np.arange(len(bg_w)) % 5) == 0
    val_data = load_val_data_and_zt(bg_w[bg_va_mask], bg_l[bg_va_mask])
    val_audios = [st.numpy().T for st in val_data["stereo"]]
    zt_audios = [st.numpy().T for st in val_data["zt_stereo"]]
    y_val = val_data["y"]

    # Extract unattenuated SELD scores & sad_max by temporarily setting sad_threshold=0.0
    seld = FrameSELDAdapter(DEVICE, ckpt_path=ckpt_path, use_cuda_graph=True, sad_threshold=0.0)
    p_seld_val, sad_val_list = [], []
    for i in range(0, len(val_audios), 32):
        outs, _, sads = seld.predict_detailed_batch(val_audios[i:i + 32], 32000)
        for o in outs:
            p_seld_val.append([o[0]["scores"][c] for c in CLASSES])
        sad_val_list.append(sads)
    p_seld_val = np.asarray(p_seld_val, dtype=np.float32)
    sad_val = np.concatenate(sad_val_list)

    p_seld_zt, sad_zt_list = [], []
    for i in range(0, len(zt_audios), 32):
        outs, _, sads = seld.predict_detailed_batch(zt_audios[i:i + 32], 32000)
        for o in outs:
            p_seld_zt.append([o[0]["scores"][c] for c in CLASSES])
        sad_zt_list.append(sads)
    p_seld_zt = np.asarray(p_seld_zt, dtype=np.float32)
    sad_zt = np.concatenate(sad_zt_list)

    ens = load_adapter("head_gpu_ensemble", ME, DEVICE)
    p_ens_val = np.concatenate([ens.predict_probs_batch(val_audios[i:i + 32], 32000) for i in range(0, len(val_audios), 32)])
    p_ens_zt = np.concatenate([ens.predict_probs_batch(zt_audios[i:i + 32], 32000) for i in range(0, len(zt_audios), 32)])

    # Calibrate sad_threshold strictly on data_val + zt_val:
    # target val_rec >= 0.90 while holding zt_fpr <= 0.14 (relaxed vs 0.625, huge drop vs 0.73 baseline!)
    best_sad_th = 0.35
    for sth in np.linspace(0.22, 0.50, 29):
        val_rec = float((sad_val >= sth).mean())
        zt_pass = float((sad_zt >= sth).mean())
        if zt_pass <= 0.13 and val_rec >= 0.90:
            best_sad_th = float(round(sth, 3))
            break
    else:
        for sth in np.linspace(0.22, 0.55, 34):
            zt_pass = float((sad_zt >= sth).mean())
            if zt_pass <= 0.15:
                best_sad_th = float(round(sth, 3))
                break

    g_val = gate_vec(sad_val, best_sad_th)[:, None]
    g_zt = gate_vec(sad_zt, best_sad_th)[:, None]
    p_seld_val_g = p_seld_val * g_val
    p_seld_zt_g = p_seld_zt * g_zt

    # Clamped [0.25, 0.55] thresholds for frame_stereo_seld
    seld_ths = calibrate_class_thresholds(p_seld_val_g, y_val, grid=np.linspace(0.25, 0.55, 13))
    seld_ths = np.clip(seld_ths, 0.25, 0.55)
    seld_mf1 = compute_macro_f1(p_seld_val_g, y_val, seld_ths)
    seld_t1 = compute_top1(p_seld_val_g, y_val)
    seld_zt_fpr = float((p_seld_zt_g >= seld_ths).any(axis=1).mean())

    # Tune hybrid blend w and clamped [0.25, 0.55] thresholds strictly on data_val + zt_val
    best_hyb = None
    for w in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
        p_h_val = (w * p_ens_val + (1.0 - w) * p_seld_val) * g_val
        p_h_zt = (w * p_ens_zt + (1.0 - w) * p_seld_zt) * g_zt
        ths = np.clip(calibrate_class_thresholds(p_h_val, y_val, grid=np.linspace(0.25, 0.55, 13)), 0.25, 0.55)
        t1 = compute_top1(p_h_val, y_val)
        mf1 = compute_macro_f1(p_h_val, y_val, ths)
        zt_fpr = float((p_h_zt >= ths).any(axis=1).mean())
        sc = 0.50 * t1 + 0.50 * mf1 - 0.15 * max(0.0, zt_fpr - 0.12)
        if best_hyb is None or sc > best_hyb[0]:
            best_hyb = (sc, w, ths, t1, mf1, zt_fpr)

    _, best_w, hyb_ths, hyb_t1, hyb_mf1, hyb_zt_fpr = best_hyb
    print(
        f"Recalibrated sad_th={best_sad_th:.3f} (val_rec={(sad_val >= best_sad_th).mean():.4f}, "
        f"zt_raw_pass={(sad_zt >= best_sad_th).mean():.4f})"
    )
    print(f"  SELD:   val_top1={seld_t1:.4f}, val_mf1={seld_mf1:.4f}, zt_fpr={seld_zt_fpr:.4f}")
    print(f"    ths: { {c: round(float(t), 3) for c, t in zip(CLASSES, seld_ths)} }")
    print(f"  HYBRID: w_ens={best_w:.2f}, val_top1={hyb_t1:.4f}, val_mf1={hyb_mf1:.4f}, zt_fpr={hyb_zt_fpr:.4f}")
    print(f"    ths: { {c: round(float(t), 3) for c, t in zip(CLASSES, hyb_ths)} }")

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    ck["sad_threshold"] = best_sad_th
    ck["class_thresholds"] = {c: float(t) for c, t in zip(CLASSES, seld_ths)}
    ck["hybrid_weight"] = float(best_w)
    ck["hybrid_thresholds"] = {c: float(t) for c, t in zip(CLASSES, hyb_ths)}
    ck["val_metrics"] = {
        **ck.get("val_metrics", {}),
        "val_top1_single_gate": round(seld_t1, 4),
        "val_mf1_single_gate": round(seld_mf1, 4),
        "zt_fpr_single_gate": round(seld_zt_fpr, 4),
        "hybrid_w": float(best_w),
        "hybrid_val_top1": round(hyb_t1, 4),
        "hybrid_val_mf1": round(hyb_mf1, 4),
        "hybrid_zt_fpr": round(hyb_zt_fpr, 4),
    }
    torch.save(ck, ckpt_path)
    print(f"Updated calibration metadata in {ckpt_path} ({ckpt_path.stat().st_size} B)")


if __name__ == "__main__":
    main()
