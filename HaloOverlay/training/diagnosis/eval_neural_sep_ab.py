"""Stage 2 3-Way A/B Benchmark: OFF vs Stage 1 (spatial_tf DSP) vs Stage 2 (NeuralSeparator) vs Both.

Strictly tunes neural_sep_alpha ONLY on data_val (1,200 scenes).
Evaluates on:
  1. train_sfx split=='val' SI-SDRi (2src_same, 2src_diff, 3src, 1src)
  2. data_test2_binaural (960 scenes: single, bg, multi, multi_recall, macro_f1, overall)
  3. data_test2_pan & data_test2_sadie (960 each: single, bg, multi, multi_recall, overall)
  4. Real session collect_map/loopback.wav + session.jsonl (compare_streams.py)
  5. NeuralSeparator CUDA (eager & CUDAGraph) ms, CPU ms, Analyzer hop ms, Peak VRAM (MB)
across both head_efficientat_mn10_game and head_gpu_ensemble.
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
from compare_streams import compare  # noqa: E402
from eval_gpu_classifier import compute_macro_f1, compute_multi_recall, compute_top1, predict_probs  # noqa: E402
from halo_analyzer.__main__ import load_config  # noqa: E402
from halo_analyzer.adapters import as_list, load_adapter  # noqa: E402
from halo_analyzer.audio import Windower  # noqa: E402
from halo_analyzer.models.neural_separator import NeuralSeparator  # noqa: E402
from halo_analyzer.pipeline import Analyzer  # noqa: E402
from halo_analyzer.protocol import encode  # noqa: E402
from halo_analyzer.separation import separate_stereo_tf  # noqa: E402
from train_neural_separator import eval_val_suite, load_stem_pools, make_val_suite  # noqa: E402

N_CLASSES = len(CLASSES)
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
MAP_DIR = ME / "diagnosis" / "surround71" / "collect_map"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_test2(data_dir: Path, gcc):
    lab = pd.read_csv(data_dir / "labels.csv")
    stereos, ys, conds, peaks = [], [], [], []
    sr_ref = 48000
    for _, g in lab.groupby("scene", sort=True):
        x, sr = sf.read(str(data_dir / g["wav"].iloc[0]), dtype="float32", always_2d=True)
        sr_ref = sr
        a = max(0, int((float(g["onset"].min()) - 0.05) * sr))
        piece = x[a:a + sr]
        if len(piece) < sr:
            piece = np.pad(piece, ((0, sr - len(piece)), (0, 0)))
        y = np.zeros(N_CLASSES, dtype=np.float32)
        for c in g["cls"]:
            y[CLS_TO_IDX[c]] = 1.0
        res = [r for r in as_list(gcc.predict(piece, sr)) if r.get("azimuth") is not None]
        azs = [float(r["azimuth"]) for r in res]
        stereos.append(piece)
        ys.append(y)
        conds.append(str(g["condition"].iloc[0]))
        peaks.append(azs if (len(azs) > 1 and max(azs) - min(azs) >= 20.0) else [])
    return {"stereos": stereos, "sr": sr_ref, "y": np.stack(ys), "conds": np.array(conds), "peaks": peaks}


def load_data_val():
    lab = pd.read_csv(ME / "data_val" / "labels.csv")
    stereos, ys = [], []
    sr_ref = 48000
    for _, g in lab.groupby("scene", sort=True):
        x, sr = sf.read(str(ME / "data_val" / g["wav"].iloc[0]), dtype="float32", always_2d=True)
        sr_ref = sr
        a = max(0, int((float(g["onset"].min()) - 0.05) * sr))
        piece = x[a:a + sr]
        if len(piece) < sr:
            piece = np.pad(piece, ((0, sr - len(piece)), (0, 0)))
        y = np.zeros(N_CLASSES, dtype=np.float32)
        for c in g["cls"]:
            y[CLS_TO_IDX[c]] = 1.0
        stereos.append(piece)
        ys.append(y)
    return {"stereos": stereos, "sr": sr_ref, "y": np.stack(ys)}


def extract_neural_stems(sep: NeuralSeparator, stereos: list[np.ndarray], sr: int) -> list[list[np.ndarray]]:
    return [[s[:, 0] for s in sep.separate(x, sr)] for x in stereos]


def _score_branches(adapter, branches_per_scene: list[list[np.ndarray]], sr: int) -> np.ndarray:
    flat, slices = [], []
    cur = 0
    for br in branches_per_scene:
        flat.extend(br)
        slices.append((cur, cur + len(br)))
        cur += len(br)
    flat_probs = predict_probs(adapter, flat, sr, batch_size=64)
    return np.stack([flat_probs[a:b].max(axis=0) for a, b in slices], axis=0)


def summarize_split(probs: np.ndarray, y: np.ndarray, conds: np.ndarray) -> dict:
    out = {}
    for cnd in ("single", "bg", "multi"):
        mask = conds == cnd
        out[cnd] = {
            "acc": round(compute_top1(probs[mask], y[mask]), 4),
            "f1": round(compute_macro_f1(probs[mask], y[mask]), 4),
        }
        if cnd == "multi":
            out[cnd]["recall"] = round(compute_multi_recall(probs, y, mask), 4)
    out["overall_acc"] = round(compute_top1(probs, y), 4)
    out["overall_f1"] = round(compute_macro_f1(probs, y), 4)
    return out


def eval_real_session(adapter, gcc, sep, wav, sr, t0, ue_records, spatial_sep: bool, neural_sep: bool, alpha: float) -> dict:
    cfg = load_config(None)
    cfg.spatial_separation = spatial_sep
    cfg.bg_subtraction = False
    cfg.neural_separation = neural_sep
    cfg.neural_sep_alpha = alpha
    analyzer = Analyzer(adapter, gcc, "gcc_phat", cfg, separator=(sep if neural_sep else None))
    windower = Windower(hop_s=cfg.hop_s)
    block_n = int(round(0.1 * sr))
    model_records = []
    win_idx = 0
    hop_times = []
    for off in range(0, len(wav), block_n):
        blk = wav[off:off + block_n]
        if len(blk) == 0:
            break
        for win in windower.push(blk, sr):
            t = win_idx * windower.hop_s
            win_idx += 1
            t_s = time.perf_counter()
            mode, events = analyzer.process(win, sr, t)
            hop_times.append((time.perf_counter() - t_s) * 1000.0)
            msg = json.loads(encode(events, mode, t).decode("utf-8"))
            model_records.append({"recv": t0 + t + 1.0, "msg": msg})
    res = compare(sorted(ue_records + model_records, key=lambda r: r["recv"]), window_s=1.0, max_az_err=30.0)
    out = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k != "per_class"}
    out["mean_hop_ms"] = round(float(np.mean(hop_times)), 3)
    return out


def bench_separator() -> dict:
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 0.2, (48000, 2)).astype(np.float32)
    res = {}
    if torch.cuda.is_available():
        for mode, cg in (("cuda_graph_ms", True), ("cuda_eager_ms", False)):
            sep = NeuralSeparator("cuda", use_cuda_graph=cg)
            for _ in range(5):
                sep.separate(audio, 48000)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(40):
                sep.separate(audio, 48000)
            torch.cuda.synchronize()
            res[mode] = round((time.perf_counter() - t0) / 40 * 1000.0, 3)
            if cg:
                res["sep_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
            del sep
    sep_cpu = NeuralSeparator("cpu", use_cuda_graph=False)
    for _ in range(2):
        sep_cpu.separate(audio, 48000)
    t0 = time.perf_counter()
    for _ in range(10):
        sep_cpu.separate(audio, 48000)
    res["cpu_ms"] = round((time.perf_counter() - t0) / 10 * 1000.0, 3)
    del sep_cpu
    return res


def main():
    # 1. Held-out train_sfx val SI-SDRi & separator latency benchmark
    _, _, _, va_w, va_l, va_c, bg_w, bg_l = load_stem_pools()
    val_suite = make_val_suite(va_w, va_l, va_c, bg_w, bg_l)
    sep = NeuralSeparator(DEVICE, use_cuda_graph=True)
    sisdri = eval_val_suite(sep.model.float() if DEVICE == "cuda" else sep.model, val_suite)
    if DEVICE == "cuda" and sep._graph is not None:
        sep.model.half()
    lat = bench_separator()
    print(f"Held-out val SI-SDRi (dB): {sisdri}", flush=True)
    print(f"Separator latency/VRAM:    {lat}", flush=True)

    gcc = load_adapter("gcc_phat", ME, "cpu")
    d_val = load_data_val()
    splits = {
        "binaural": load_test2(ME / "data_test2_binaural", gcc),
        "pan": load_test2(ME / "data_test2_pan", gcc),
        "sadie": load_test2(ME / "data_test2_sadie", gcc),
    }

    print("Extracting Stage 2 active stems on data_val & data_test2_{binaural,pan,sadie}...", flush=True)
    val_stems = extract_neural_stems(sep, d_val["stereos"], d_val["sr"])
    split_stems = {k: extract_neural_stems(sep, v["stereos"], v["sr"]) for k, v in splits.items()}

    meta = json.loads((MAP_DIR / "loopback.wav.json").read_text(encoding="utf-8"))
    t0 = float(meta["t0"])
    wav_map, sr_map = sf.read(str(MAP_DIR / "loopback.wav"), dtype="float32", always_2d=True)
    ue_records = [
        json.loads(line)
        for line in (MAP_DIR / "session.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("msg", {}).get("src") == "ue"
    ]

    report = {"sisdri_val": sisdri, "separator_bench": lat, "models": {}}

    for clf_name in ("head_efficientat_mn10_game", "head_gpu_ensemble"):
        print(f"\n=== 3-Way A/B: {clf_name} ===", flush=True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        ad = load_adapter(clf_name, ME, DEVICE)

        # Tune alpha strictly on data_val
        p_val_orig = predict_probs(ad, [s.mean(axis=1) for s in d_val["stereos"]], d_val["sr"], batch_size=64)
        p_val_stem = _score_branches(ad, val_stems, d_val["sr"])
        best_alpha, best_val_sc = 0.85, -1.0
        for a in (0.65, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
            pf = np.maximum(p_val_orig, a * p_val_stem)
            sc = 0.5 * compute_top1(pf, d_val["y"]) + 0.5 * compute_macro_f1(pf, d_val["y"])
            if sc > best_val_sc:
                best_val_sc, best_alpha = sc, float(a)
        print(f"  Tuned neural_sep_alpha on data_val = {best_alpha:.2f} (val score {best_val_sc:.4f})", flush=True)

        m_res = {"tuned_alpha": best_alpha, "splits": {}, "real_session": {}}
        for sname, sdata in splits.items():
            monos = [s.mean(axis=1) for s in sdata["stereos"]]
            p_orig = predict_probs(ad, monos, sdata["sr"], batch_size=64)
            p_tf = p_orig.copy()
            multi_idx = [i for i, azs in enumerate(sdata["peaks"]) if azs]
            if multi_idx:
                tf_b = [[w[:, 0] for w in separate_stereo_tf(sdata["stereos"][i], sdata["sr"], sdata["peaks"][i])] for i in multi_idx]
                p_tf_m = _score_branches(ad, tf_b, sdata["sr"])
                for rj, oi in enumerate(multi_idx):
                    p_tf[oi] = p_tf_m[rj]
            p_nstem = _score_branches(ad, split_stems[sname], sdata["sr"])
            p_neural = np.maximum(p_orig, best_alpha * p_nstem)
            p_both = np.maximum(p_tf, best_alpha * p_nstem)

            m_res["splits"][sname] = {
                "off": summarize_split(p_orig, sdata["y"], sdata["conds"]),
                "stage1_tf": summarize_split(p_tf, sdata["y"], sdata["conds"]),
                "stage2_neural": summarize_split(p_neural, sdata["y"], sdata["conds"]),
                "both_tf_neural": summarize_split(p_both, sdata["y"], sdata["conds"]),
            }
            print(f"  {sname}: {json.dumps(m_res['splits'][sname])}", flush=True)

        for tag, sp, ns in (("off", False, False), ("stage1_tf", True, False), ("stage2_neural", False, True), ("both_tf_neural", True, True)):
            m_res["real_session"][tag] = eval_real_session(ad, gcc, sep, wav_map, sr_map, t0, ue_records, sp, ns, best_alpha)
        print(f"  real_session: {json.dumps(m_res['real_session'])}", flush=True)

        if torch.cuda.is_available():
            m_res["peak_combined_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)

        report["models"][clf_name] = m_res
        del ad
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path = ME / "diagnosis" / "neural_sep_ab.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 2 3-Way A/B report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
