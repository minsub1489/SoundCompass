"""Comprehensive 4-Way A/B Benchmark for 2026 Frame-Level Stereo SED-SELD (frame_stereo_seld).

Compares apples-to-apples:
  1. head_efficientat_mn10_game + gcc_phat (Baseline 1)
  2. head_gpu_ensemble + gcc_phat (Baseline 2)
  3. frame_stereo_seld (Unified Joint Classifier + Spatial)
  4. hybrid: frame_stereo_seld (Spatial + SAD Gate) + head_gpu_ensemble

Metrics:
  - data_val (1,200) + held-out esc50_bg Zero-Target (96) -> top1, macro_f1, zt_fpr
  - data_test2_{binaural,pan,sadie} (960 each) -> single, bg, multi, overall, macro_f1, multi_recall, single_az_mae, multi_az_mae, dist_mae
  - collect_test (191) -> 1.0s, 0.25s top1
  - collect_map real session -> recall, precision, F1, class_acc, class_acc_excl_other, az_mae, dist_bin_acc, latency_ms_median,
      key per-class metrics (Gunshot, Footstep, Door, GlassBreak, Throwable, Alarm, Explosion) + absent-class FP count!
  - CUDA/CPU latency (ms) & Peak VRAM (MB).
"""
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[3]
ME = ROOT / "HaloOverlay" / "training"
AN = ROOT / "HaloOverlay" / "analyzer"
TOOLS = ROOT / "HaloOverlay" / "tools"
os.environ.setdefault("HF_HOME", str(ME / "hf-cache"))

sys.path.insert(0, str(AN))
sys.path.insert(0, str(ME))
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(ME / "diagnosis"))

from adapters._common import CLASSES  # noqa: E402
from compare_streams import _onsets, _wrap, compare  # noqa: E402
from eval_gpu_classifier import (  # noqa: E402
    compute_macro_f1,
    compute_multi_recall,
    compute_top1,
    load_collect_test,
)
from evaluate import ang_err, fold_front, match  # noqa: E402
from halo_analyzer.__main__ import load_config  # noqa: E402
from halo_analyzer.adapters import as_list as adapter_as_list, load_adapter  # noqa: E402
from halo_analyzer.audio import Windower  # noqa: E402
from halo_analyzer.models.frame_stereo_seld import Adapter as FrameSELDAdapter  # noqa: E402
from halo_analyzer.pipeline import Analyzer  # noqa: E402
from halo_analyzer.protocol import encode  # noqa: E402
from train_2026_frame_seld import load_val_data_and_zt  # noqa: E402
from train_neural_separator import load_stem_pools  # noqa: E402

N_CLASSES = len(CLASSES)
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
MAP_DIR = ME / "diagnosis" / "surround71" / "collect_map"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_stereo_scene_split(data_dir: Path) -> dict:
    lab = pd.read_csv(data_dir / "labels.csv")
    stereos, ys, conds, gts_list, non_dry = [], [], [], [], []
    sr_ref = 48000
    for _, g in lab.groupby("scene", sort=True):
        x, sr = sf.read(str(data_dir / g["wav"].iloc[0]), dtype="float32", always_2d=True)
        sr_ref = sr
        a = max(0, int((float(g["onset"].min()) - 0.05) * sr))
        piece = x[a:a + sr]
        if len(piece) < sr:
            piece = np.pad(piece, ((0, sr - len(piece)), (0, 0)))
        if piece.shape[1] == 1:
            piece = np.repeat(piece, 2, axis=1)
        y = np.zeros(N_CLASSES, dtype=np.float32)
        for c in g["cls"]:
            y[CLS_TO_IDX[c]] = 1.0
        stereos.append(piece)
        ys.append(y)
        conds.append(str(g["condition"].iloc[0]))
        non_dry.append(str(g["acoustics"].iloc[0]) != "dry")
        gts_list.append([{"cls": r.cls, "azimuth": float(r.azimuth), "distance": float(r.distance)} for r in g.itertuples()])
    return {"stereos": stereos, "sr": sr_ref, "y": np.stack(ys), "conds": np.array(conds), "non_dry": np.array(non_dry), "gts": gts_list}


def run_batch(adapter, audios: list[np.ndarray], sr: int, bs: int = 32) -> list[list[dict]]:
    out = []
    if hasattr(adapter, "predict_batch"):
        for i in range(0, len(audios), bs):
            out.extend([adapter_as_list(r) for r in adapter.predict_batch(audios[i:i + bs], sr)])
    else:
        for a in audios:
            out.append(adapter_as_list(adapter.predict(a, sr)))
    return out


def results_to_probs(res_list: list[list[dict]]) -> np.ndarray:
    p = np.zeros((len(res_list), N_CLASSES), dtype=np.float32)
    for i, items in enumerate(res_list):
        sc = items[0].get("scores") or {}
        for j, c in enumerate(CLASSES):
            p[i, j] = float(sc.get(c, 0.0))
    return p


def score_test2_joint(cls_res: list[list[dict]], spa_res: list[list[dict]] | None, data: dict, th_vec: float | np.ndarray) -> dict:
    probs = results_to_probs(cls_res)
    y, conds, gts_list, non_dry = data["y"], data["conds"], data["gts"], data["non_dry"]

    res = {}
    for cnd in ("single", "bg", "multi"):
        m = conds == cnd
        res[f"{cnd}_acc"] = round(compute_top1(probs[m], y[m]), 4)
    res["overall_acc"] = round(compute_top1(probs, y), 4)
    res["macro_f1"] = round(compute_macro_f1(probs, y, th_vec), 4)
    res["multi_recall"] = round(compute_multi_recall(probs, y, conds == "multi", th_vec), 4)

    # Spatial MAE on matched events
    single_errs, multi_errs, dist_errs = [], [], []
    for i, gts in enumerate(gts_list):
        preds = cls_res[i] if spa_res is None else spa_res[i]
        assign = match(preds, gts)
        is_m = len(gts) > 1
        for gi, gt in enumerate(gts):
            pi = assign[gi]
            if pi is not None and preds[pi].get("azimuth") is not None:
                err = float(ang_err(fold_front(preds[pi]["azimuth"]), fold_front(gt["azimuth"])))
                (multi_errs if is_m else single_errs).append(err)
                if non_dry[i] and preds[pi].get("distance") is not None:
                    dist_errs.append(abs(float(preds[pi]["distance"]) - gt["distance"]))
    res["single_az_mae"] = round(float(np.mean(single_errs)), 2) if single_errs else float("nan")
    res["multi_az_mae"] = round(float(np.mean(multi_errs)), 2) if multi_errs else float("nan")
    res["dist_mae"] = round(float(np.mean(dist_errs)), 2) if dist_errs else float("nan")
    return res


def _gunshot_diag(ue_sub: list[dict], mod_sub: list[dict]) -> dict:
    ue_g = [o for o in _onsets(ue_sub, "ue") if o["cls"] == "Gunshot"]
    mod_g = [o for o in _onsets(mod_sub, "model") if o["cls"] == "Gunshot"]
    raw_errs, fold_errs, ue_azs, pred_azs = [], [], [], []
    for g in ue_g:
        cands = [m for m in mod_g if 0.0 <= m["recv"] - g["recv"] <= 1.0]
        if not cands:
            continue
        best = min(cands, key=lambda m: min(abs(_wrap(m["az"] - g["az"])), abs(_wrap(180.0 - m["az"] - g["az"]))))
        re = abs(_wrap(best["az"] - g["az"]))
        fe = min(re, abs(_wrap(180.0 - best["az"] - g["az"])))
        raw_errs.append(re)
        fold_errs.append(fe)
        ue_azs.append(float(g["az"]))
        pred_azs.append(float(best["az"]))
    return {
        "ue_count": len(ue_g),
        "pred_count": len(mod_g),
        "time_window_hits": len(raw_errs),
        "mean_ue_az": (round(float(np.mean(ue_azs)), 2) if ue_azs else None),
        "mean_pred_az": (round(float(np.mean(pred_azs)), 2) if pred_azs else None),
        "median_raw_az_err": (round(float(np.median(raw_errs)), 2) if raw_errs else None),
        "median_fold_az_err": (round(float(np.median(fold_errs)), 2) if fold_errs else None),
    }


def _score_session_slice(ue_sub: list[dict], mod_sub: list[dict], mean_hop_ms: float) -> dict:
    combined = sorted(ue_sub + mod_sub, key=lambda r: r["recv"])
    res = compare(combined, window_s=1.0, max_az_err=30.0)
    pc = res["per_class"]
    absent_fps = sum(int(v["n_pred"]) for v in pc.values() if v["n_truth"] == 0)
    tot_correct = sum(int(v["n_correct"]) for v in pc.values())
    matched_excl_other = sum(int(v["n_matched"]) for k, v in pc.items() if k != "Other")
    cls_acc_excl = tot_correct / matched_excl_other if matched_excl_other else float("nan")

    key_classes = {
        c: {
            "truth": pc[c]["n_truth"], "pred": pc[c]["n_pred"],
            "correct": pc[c]["n_correct"], "f1": (round(pc[c]["f1"], 3) if not np.isnan(pc[c]["f1"]) else None),
        }
        for c in ("Gunshot", "Footstep", "Door", "GlassBreak", "Throwable", "Alarm", "Explosion")
        if c in pc
    }
    return {
        "n_matched": res["n_matched"], "recall": round(res["recall"], 4), "precision": round(res["precision"], 4),
        "f1": round(res["f1"], 4), "class_acc": round(res["class_acc"], 4),
        "class_acc_excl_other": round(cls_acc_excl, 4),
        "absent_class_fps": absent_fps,
        "az_mae": round(res["az_mae"], 2), "dist_bin_acc": round(res["dist_bin_acc"], 4),
        "latency_ms_median": round(res["latency_ms_median"], 1),
        "mean_hop_ms": round(mean_hop_ms, 2),
        "key_classes": key_classes,
        "gunshot_diag": _gunshot_diag(ue_sub, mod_sub),
    }


def eval_real_session_detailed(clf, spa, spa_name: str, wav, sr, t0, ue_records) -> dict:
    cfg = load_config(None)
    analyzer = Analyzer(clf, spa, spa_name, cfg)
    windower = Windower(hop_s=cfg.hop_s)
    block_n = int(round(0.1 * sr))
    model_records = []
    win_idx = 0
    hop_ms = []
    for off in range(0, len(wav), block_n):
        blk = wav[off:off + block_n]
        if len(blk) == 0:
            break
        for win in windower.push(blk, sr):
            t = win_idx * windower.hop_s
            win_idx += 1
            t_s = time.perf_counter()
            mode, events = analyzer.process(win, sr, t)
            hop_ms.append((time.perf_counter() - t_s) * 1000.0)
            msg = json.loads(encode(events, mode, t).decode("utf-8"))
            model_records.append({"recv": t0 + t + 1.0, "msg": msg})

    wav_dur_s = len(wav) / float(sr)
    cutoff = t0 + wav_dur_s
    ue_180 = [r for r in ue_records if r["recv"] <= cutoff]
    mod_180 = [r for r in model_records if r["recv"] <= cutoff]
    mh = float(np.mean(hop_ms))
    return {
        "fair_180s": _score_session_slice(ue_180, mod_180, mh),
        "full_214s": _score_session_slice(ue_records, model_records, mh),
    }


def bench_adapter_pair(clf, spa) -> dict:
    rng = np.random.default_rng(77)
    st = rng.normal(0, 0.2, (48000, 2)).astype(np.float32)
    for _ in range(5):
        clf.predict(st, 48000)
        if spa is not clf:
            spa.predict(st, 48000)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(40):
        clf.predict(st, 48000)
        if spa is not clf:
            spa.predict(st, 48000)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
        vram = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    else:
        vram = 0.0
    cuda_ms = (time.perf_counter() - t0) / 40 * 1000.0
    return {"k1_ms": round(cuda_ms, 2), "vram_mb": round(vram, 1)}


def main():
    _, _, _, _, _, _, bg_w, bg_l = load_stem_pools()
    bg_va_mask = (np.arange(len(bg_w)) % 5) == 0
    val_data = load_val_data_and_zt(bg_w[bg_va_mask], bg_l[bg_va_mask])
    # Note: convert 32 kHz val_data tensors -> numpy (32000, 2) so adapter resamples cleanly if needed
    val_audios_32k = [st.numpy().T for st in val_data["stereo"]]
    zt_audios_32k = [st.numpy().T for st in val_data["zt_stereo"]]

    splits = {
        "binaural": load_stereo_scene_split(ME / "data_test2_binaural"),
        "pan": load_stereo_scene_split(ME / "data_test2_pan"),
        "sadie": load_stereo_scene_split(ME / "data_test2_sadie"),
    }
    col = load_collect_test()

    meta = json.loads((MAP_DIR / "loopback.wav.json").read_text(encoding="utf-8"))
    t0 = float(meta["t0"])
    wav_map, sr_map = sf.read(str(MAP_DIR / "loopback.wav"), dtype="float32", always_2d=True)
    ue_records = [
        json.loads(line)
        for line in (MAP_DIR / "session.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("msg", {}).get("src") == "ue"
    ]

    gcc = load_adapter("gcc_phat", ME, "cpu")
    seld = FrameSELDAdapter(DEVICE, use_cuda_graph=True)

    # Pre-bench CPU latency of frame_stereo_seld too
    seld_cpu = FrameSELDAdapter("cpu", use_cuda_graph=False)
    st_test = np.random.default_rng(0).normal(0, 0.2, (48000, 2)).astype(np.float32)
    seld_cpu.predict(st_test, 48000)
    t_c = time.perf_counter()
    for _ in range(10):
        seld_cpu.predict(st_test, 48000)
    seld_cpu_ms = round((time.perf_counter() - t_c) / 10 * 1000.0, 2)
    del seld_cpu

    report = {"frame_stereo_seld_cpu_ms": seld_cpu_ms, "systems": {}}

    systems = [
        ("1_eat_game_plus_gcc", lambda: (load_adapter("head_efficientat_mn10_game", ME, DEVICE), gcc, "gcc_phat")),
        ("2_gpu_ensemble_plus_gcc", lambda: (load_adapter("head_gpu_ensemble", ME, DEVICE), gcc, "gcc_phat")),
        ("3_frame_stereo_seld", lambda: (load_adapter("frame_stereo_seld", ME, DEVICE), None, "frame_stereo_seld")),
        ("4_head_hybrid_seld", lambda: (load_adapter("head_hybrid_seld", ME, DEVICE), None, "head_hybrid_seld")),
    ]
    del seld
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for sys_name, loader in systems:
        print(f"\n=== Benchmarking {sys_name} ===", flush=True)
        clf, spa, spa_name = loader()
        if spa is None:
            spa = clf
        th_map = getattr(clf, "recommended_thresholds", None)
        th_vec = np.array([float(th_map[c]) for c in CLASSES], dtype=np.float32) if th_map else 0.4

        p_val = results_to_probs(run_batch(clf, val_audios_32k, 32000))
        p_zt = results_to_probs(run_batch(clf, zt_audios_32k, 32000))
        zt_fpr = float((p_zt >= th_vec).any(axis=1).mean())

        sys_res = {
            "val": {"top1": round(compute_top1(p_val, val_data["y"]), 4), "macro_f1": round(compute_macro_f1(p_val, val_data["y"], th_vec), 4), "zt_fpr": round(zt_fpr, 4)},
            "test2": {},
            "collect_test": {},
            "real_session": eval_real_session_detailed(clf, spa, spa_name, wav_map, sr_map, t0, ue_records),
            "bench": bench_adapter_pair(clf, spa),
        }

        for sname, sdata in splits.items():
            cls_r = run_batch(clf, sdata["stereos"], sdata["sr"])
            spa_r = None if (spa is clf) else run_batch(spa, sdata["stereos"], sdata["sr"])
            sys_res["test2"][sname] = score_test2_joint(cls_r, spa_r, sdata, th_vec)

        p1 = results_to_probs(run_batch(clf, col["clips_1s"], col["sr"]))
        p025 = results_to_probs(run_batch(clf, col["clips_025s"], col["sr"]))
        sys_res["collect_test"] = {
            "top1_1s": round(compute_top1(p1, col["y"]), 4),
            "top1_025s": round(compute_top1(p025, col["y"]), 4),
        }

        report["systems"][sys_name] = sys_res
        print(f"  val={sys_res['val']} col={sys_res['collect_test']} bench={sys_res['bench']}", flush=True)
        print(f"  test2={json.dumps(sys_res['test2'])}", flush=True)
        print(f"  real_session={json.dumps(sys_res['real_session'])}", flush=True)

        del clf
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path = ME / "diagnosis" / "seld_2026_ab_v2.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full 2026 SELD A/B report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
