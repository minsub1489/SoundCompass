"""Common GPU classifier evaluation harness across all 5 SoundCompass benchmarks + latency & VRAM.

Evaluates any classifier adapter (or --baseline efficientat_mn10_game / clap_general_game / any built-in model)
on:
  1. data_val (1,200 scenes: top1, macro_f1)
  2. data_test2_binaural (960 scenes: single_acc, all_acc, macro_f1, multi_recall)
  3. data_test2_pan (960 scenes: single_acc, all_acc)
  4. data_test2_sadie (960 scenes: single_acc, all_acc)
  5. collect_test clean45 (191 clips @ 1.0s & 0.25s: top1_1s, top1_025s, per_class_1s)
  6. CUDA latency (k=1, k=3 ms) and peak VRAM (MB).
"""
import argparse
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
os.environ.setdefault("HF_HOME", str(ME / "hf-cache"))

sys.path.insert(0, str(AN))
sys.path.insert(0, str(ME))

from adapters._common import CLASSES  # noqa: E402
from halo_analyzer.adapters import load_adapter  # noqa: E402

N_CLASSES = len(CLASSES)
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def load_scene_split(data_dir: Path, crop_s: float = 1.0) -> dict:
    lab = pd.read_csv(data_dir / "labels.csv")
    audios, ys, is_single = [], [], []
    sr_ref = 48000
    for _, g in lab.groupby("scene", sort=True):
        x, sr = sf.read(str(data_dir / g["wav"].iloc[0]), dtype="float32", always_2d=True)
        sr_ref = sr
        a = max(0, int((float(g["onset"].min()) - 0.05) * sr))
        n = int(round(crop_s * sr))
        piece = x[a:a + n]
        if len(piece) < n:
            piece = np.pad(piece, ((0, n - len(piece)), (0, 0)))
        mono = piece.mean(axis=1)
        y = np.zeros(N_CLASSES, dtype=np.float32)
        for c in g["cls"]:
            y[CLS_TO_IDX[c]] = 1.0
        audios.append(mono)
        ys.append(y)
        is_single.append(int(g["n_events"].iloc[0]) == 1)
    return {
        "audios": audios,
        "sr": sr_ref,
        "y": np.stack(ys),
        "single": np.array(is_single, dtype=bool),
    }


def load_collect_test() -> dict:
    d = pd.read_csv(ME / "diagnosis" / "surround71" / "collect_test" / "labels.csv")
    d = d[d.clean45 | d.file.astype(str).str.startswith("halomix_")].reset_index(drop=True)
    clips_1s, clips_025s, ys, cls_names = [], [], [], []
    sr_ref = 48000
    base = ME / "diagnosis" / "surround71" / "collect_test" / "clips"
    for r in d.itertuples():
        x, sr = sf.read(str(base / r.file), dtype="float32", always_2d=True)
        sr_ref = sr
        a0 = max(0, int(round(0.25 * sr)))
        c1 = np.zeros(sr, dtype=np.float32)
        p1 = x[a0:a0 + sr].mean(axis=1)
        c1[:len(p1)] = p1
        c025 = np.zeros(sr, dtype=np.float32)
        p025 = x[a0:a0 + int(0.25 * sr)].mean(axis=1)
        c025[:len(p025)] = p025
        y = np.zeros(N_CLASSES, dtype=np.float32)
        y[CLS_TO_IDX[r.cls]] = 1.0
        clips_1s.append(c1)
        clips_025s.append(c025)
        ys.append(y)
        cls_names.append(r.cls)
    return {
        "clips_1s": clips_1s,
        "clips_025s": clips_025s,
        "sr": sr_ref,
        "y": np.stack(ys),
        "cls_names": cls_names,
    }


def load_all_eval_datasets() -> dict:
    return {
        "data_val": load_scene_split(ME / "data_val"),
        "data_test2_binaural": load_scene_split(ME / "data_test2_binaural"),
        "data_test2_pan": load_scene_split(ME / "data_test2_pan"),
        "data_test2_sadie": load_scene_split(ME / "data_test2_sadie"),
        "collect_test": load_collect_test(),
    }


def _extract_probs(results: list[list[dict]], classes: list[str] = CLASSES) -> np.ndarray:
    probs = np.zeros((len(results), len(classes)), dtype=np.float32)
    for i, res in enumerate(results):
        item = res[0] if isinstance(res, list) else res
        sc = item.get("scores") or {}
        if sc:
            for j, c in enumerate(classes):
                probs[i, j] = float(sc.get(c, 0.0))
        else:
            for r in (res if isinstance(res, list) else [res]):
                if r.get("class") in CLS_TO_IDX:
                    probs[i, CLS_TO_IDX[r["class"]]] = max(probs[i, CLS_TO_IDX[r["class"]]], 1.0)
    return probs


def predict_probs(adapter, audios: list[np.ndarray], sr: int, batch_size: int = 32) -> np.ndarray:
    if hasattr(adapter, "predict_probs_batch"):
        outs = []
        for i in range(0, len(audios), batch_size):
            outs.append(adapter.predict_probs_batch(audios[i:i + batch_size], sr))
        return np.concatenate(outs, axis=0)
    all_res = []
    if hasattr(adapter, "predict_batch"):
        for i in range(0, len(audios), batch_size):
            all_res.extend(adapter.predict_batch(audios[i:i + batch_size], sr))
    else:
        for a in audios:
            all_res.append(adapter.predict(a, sr))
    return _extract_probs(all_res)


def compute_top1(probs: np.ndarray, y: np.ndarray) -> float:
    return float(y[np.arange(len(y)), probs.argmax(1)].mean())


def compute_macro_f1(probs: np.ndarray, y: np.ndarray, thresh: float | np.ndarray = 0.4) -> float:
    pred = probs >= thresh
    f1s = []
    for c in range(y.shape[1]):
        tp = float((pred[:, c] & (y[:, c] > 0.5)).sum())
        fp = float((pred[:, c] & (y[:, c] <= 0.5)).sum())
        fn = float((~pred[:, c] & (y[:, c] > 0.5)).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def compute_multi_recall(probs: np.ndarray, y: np.ndarray, multi_mask: np.ndarray, thresh: float | np.ndarray = 0.5) -> float:
    """Recall on n_events > 1 scenes using standard top-1 + up to 2 above thresh rule."""
    hits, total = 0, 0
    th_vec = np.broadcast_to(np.asarray(thresh, dtype=np.float32), probs.shape[1])
    for i in np.where(multi_mask)[0]:
        p = probs[i]
        order = np.argsort(-p)
        picks = {int(order[0])}
        for idx in order[1:3]:
            if p[idx] >= th_vec[idx]:
                picks.add(int(idx))
        gt = set(int(c) for c in np.where(y[i] > 0.5)[0])
        hits += len(picks & gt)
        total += len(gt)
    return hits / total if total else float("nan")


def calibrate_class_thresholds(probs_val: np.ndarray, y_val: np.ndarray, grid=None) -> np.ndarray:
    """Coordinate-wise optimal per-class threshold on data_val maximizing per-class F1 (never touches test!)."""
    if grid is None:
        grid = np.linspace(0.15, 0.80, 27)
    ths = np.full(y_val.shape[1], 0.4, dtype=np.float32)
    for c in range(y_val.shape[1]):
        best_f1, best_t = -1.0, 0.4
        gt = y_val[:, c] > 0.5
        if not gt.any():
            continue
        for t in grid:
            pred = probs_val[:, c] >= t
            tp = float((pred & gt).sum())
            fp = float((pred & ~gt).sum())
            fn = float((~pred & gt).sum())
            f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        ths[c] = best_t
    return ths


def bench_cuda_latency_vram(adapter) -> dict:
    if not torch.cuda.is_available():
        return {"cuda_k1_ms": float("nan"), "cuda_k3_ms": float("nan"), "vram_mb": 0.0}
    rng = np.random.default_rng(123)
    c1 = rng.normal(0, 0.2, 48000).astype(np.float32)
    c3 = [rng.normal(0, 0.2, 48000).astype(np.float32) for _ in range(3)]
    for _ in range(5):
        adapter.predict(c1, 48000)
        if hasattr(adapter, "predict_batch"):
            adapter.predict_batch(c3, 48000)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    n = 40
    t0 = time.perf_counter()
    for _ in range(n):
        adapter.predict(c1, 48000)
    torch.cuda.synchronize()
    k1_ms = (time.perf_counter() - t0) / n * 1000.0

    t0 = time.perf_counter()
    for _ in range(n):
        if hasattr(adapter, "predict_batch"):
            adapter.predict_batch(c3, 48000)
        else:
            for c in c3:
                adapter.predict(c, 48000)
    torch.cuda.synchronize()
    k3_ms = (time.perf_counter() - t0) / n * 1000.0
    vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return {"cuda_k1_ms": k1_ms, "cuda_k3_ms": k3_ms, "vram_mb": vram_mb}


def _score_from_probs(
    name: str,
    p_val: np.ndarray,
    p_splits: dict[str, np.ndarray],
    p1: np.ndarray,
    p025: np.ndarray,
    datasets: dict,
    lat: dict,
    eff_th: float | np.ndarray,
    calibrated_thresholds: list[float] | None = None,
) -> dict:
    dv = datasets["data_val"]
    row = {
        "name": name,
        "val_top1": compute_top1(p_val, dv["y"]),
        "val_macro_f1": compute_macro_f1(p_val, dv["y"], eff_th),
    }
    for split_key, short in (("data_test2_binaural", "bin"), ("data_test2_pan", "pan"), ("data_test2_sadie", "sadie")):
        ds = datasets[split_key]
        p = p_splits[split_key]
        row[f"{short}_single"] = compute_top1(p[ds["single"]], ds["y"][ds["single"]])
        row[f"{short}_all"] = compute_top1(p, ds["y"])
        if split_key == "data_test2_binaural":
            row["bin_macro_f1"] = compute_macro_f1(p, ds["y"], eff_th)
            row["bin_multi_recall"] = compute_multi_recall(p, ds["y"], ~ds["single"], 0.5 if isinstance(eff_th, float) else eff_th)

    ct = datasets["collect_test"]
    row["collect_1s"] = compute_top1(p1, ct["y"])
    row["collect_025s"] = compute_top1(p025, ct["y"])
    per_cls = {}
    pred_idx = p1.argmax(1)
    true_idx = ct["y"].argmax(1)
    for c_idx, c_name in enumerate(CLASSES):
        mask = true_idx == c_idx
        if mask.any():
            per_cls[c_name] = float((pred_idx[mask] == true_idx[mask]).mean())
    row["collect_per_class_1s"] = per_cls
    row.update(lat)
    if calibrated_thresholds is not None:
        row["calibrated_thresholds"] = calibrated_thresholds
    return row


def evaluate_adapter(name: str, adapter, datasets: dict, thresh: float | np.ndarray = 0.4,
                     calibrate_on_val: bool = False, return_both: bool = False):
    dv = datasets["data_val"]
    p_val = predict_probs(adapter, dv["audios"], dv["sr"])
    p_splits = {
        k: predict_probs(adapter, datasets[k]["audios"], datasets[k]["sr"])
        for k in ("data_test2_binaural", "data_test2_pan", "data_test2_sadie")
    }
    ct = datasets["collect_test"]
    p1 = predict_probs(adapter, ct["clips_1s"], ct["sr"])
    p025 = predict_probs(adapter, ct["clips_025s"], ct["sr"])
    lat = bench_cuda_latency_vram(adapter)

    if return_both:
        r_std = _score_from_probs(name, p_val, p_splits, p1, p025, datasets, lat, thresh)
        cal_th = calibrate_class_thresholds(p_val, dv["y"])
        r_cal = _score_from_probs(
            f"{name}_cal", p_val, p_splits, p1, p025, datasets, lat, cal_th,
            calibrated_thresholds=[round(float(x), 3) for x in cal_th],
        )
        return r_std, r_cal

    eff_th = calibrate_class_thresholds(p_val, dv["y"]) if calibrate_on_val else thresh
    cal_list = [round(float(x), 3) for x in eff_th] if calibrate_on_val else None
    return _score_from_probs(name, p_val, p_splits, p1, p025, datasets, lat, eff_th, cal_list)


def format_summary_row(r: dict) -> str:
    return (
        f"{r['name']:28s} | "
        f"val={r['val_top1']:.3f}/{r['val_macro_f1']:.3f} | "
        f"bin={r['bin_single']:.3f}/{r['bin_all']:.3f}/f1={r['bin_macro_f1']:.3f}/mr={r['bin_multi_recall']:.3f} | "
        f"pan={r['pan_single']:.3f}/{r['pan_all']:.3f} | "
        f"sadie={r['sadie_single']:.3f}/{r['sadie_all']:.3f} | "
        f"col={r['collect_1s']:.3f}/{r['collect_025s']:.3f} | "
        f"k1={r['cuda_k1_ms']:.2f}ms k3={r['cuda_k3_ms']:.2f}ms vram={r['vram_mb']:.0f}MB"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", nargs="+", default=["head_efficientat_mn10_game", "head_clap_general_game"])
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    datasets = load_all_eval_datasets()
    rows = []
    for name in args.adapters:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        ad = load_adapter(name, ME, "cuda" if torch.cuda.is_available() else "cpu")
        row = evaluate_adapter(name, ad, datasets)
        rows.append(row)
        print(format_summary_row(row), flush=True)
        print(f"  per-class collect_test 1.0s: { {k: round(v, 3) for k, v in row['collect_per_class_1s'].items()} }", flush=True)
        del ad
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
