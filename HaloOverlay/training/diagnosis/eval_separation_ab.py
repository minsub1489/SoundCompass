"""Quantitative Before vs After A/B benchmark for Stage 1 overlapping-sound separation.

Measures OFF vs Spatial TF-Masking vs Wiener Subtraction (fg_only & fuse) vs Both on:
  1. data_test2_binaural (960 scenes: single, bg, multi -> cls_acc, macro_f1, multi_recall)
  2. data_test2_pan (960 scenes: single, bg, multi -> cls_acc, macro_f1, multi_recall)
  3. 7.1 Surround synthetic 2-source & 3-source overlaps (linear steer vs separate_surround_tf: SNR dB + cls_acc + recall)
  4. Real recorded session (collect_map/loopback.wav + session.jsonl via compare_streams.py)
  5. DSP micro-benchmark latency (ms)
using both head_efficientat_mn10_game and head_gpu_ensemble.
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
from halo_analyzer.pipeline import Analyzer, AnalyzerConfig  # noqa: E402
from halo_analyzer.protocol import encode  # noqa: E402
from halo_analyzer.separation import extract_foreground_wiener, separate_stereo_tf, separate_surround_tf  # noqa: E402
from halo_analyzer.surround import LAYOUT_71, steer, surround_peaks  # noqa: E402

N_CLASSES = len(CLASSES)
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
MAP_DIR = ME / "diagnosis" / "surround71" / "collect_map"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def pan_71(mono: np.ndarray, az_deg: float) -> np.ndarray:
    """Pan mono waveform onto 7.1 channels weighted by cos(angle - az)^4."""
    out = np.zeros((len(mono), 8), dtype=np.float32)
    gains = np.zeros(8, dtype=np.float32)
    for ch, ang in LAYOUT_71.items():
        if ang is not None:
            diff = np.radians((ang - az_deg + 180.0) % 360.0 - 180.0)
            gains[ch] = max(0.0, float(np.cos(diff))) ** 4.0
    gains /= float(np.sqrt((gains ** 2).sum()) + 1e-9)
    for ch in range(8):
        out[:, ch] = mono * gains[ch]
    return out


def snr_db(ref: np.ndarray, est: np.ndarray) -> float:
    r = ref.ravel().astype(np.float64)
    e = est.ravel().astype(np.float64)
    alpha = float(np.dot(e, r) / (np.dot(e, e) + 1e-12))
    proj = alpha * e
    noise = proj - r
    return float(10.0 * np.log10((np.sum(r ** 2) + 1e-12) / (np.sum(noise ** 2) + 1e-12)))


def load_stereo_test2(data_dir: Path, gcc):
    lab = pd.read_csv(data_dir / "labels.csv")
    stereos, ys, conds, peaks_list = [], [], [], []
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
        peaks_list.append(azs if (len(azs) > 1 and max(azs) - min(azs) >= 20.0) else [])
    return {"stereos": stereos, "sr": sr_ref, "y": np.stack(ys), "conds": np.array(conds), "peaks": peaks_list}


def _agg_max_probs(adapter, branches_per_scene: list[list[np.ndarray]], sr: int) -> np.ndarray:
    flat, slices = [], []
    cur = 0
    for br in branches_per_scene:
        flat.extend(br)
        slices.append((cur, cur + len(br)))
        cur += len(br)
    flat_probs = predict_probs(adapter, flat, sr)
    return np.stack([flat_probs[a:b].max(axis=0) for a, b in slices], axis=0)


def eval_stereo_modes(adapter, split_data: dict) -> dict:
    stereos, sr, y, conds, peaks = split_data["stereos"], split_data["sr"], split_data["y"], split_data["conds"], split_data["peaks"]
    monos = [s.mean(axis=1) for s in stereos]
    fg_monos = [extract_foreground_wiener(m, sr) for m in monos]

    # Run base mono & fg_mono once, and ONLY evaluate multi-peak branches for scenes that actually have 2+ peaks
    p_orig_mono = predict_probs(adapter, monos, sr, batch_size=64)
    p_fg = predict_probs(adapter, fg_monos, sr, batch_size=64)

    multi_idx = [i for i, azs in enumerate(peaks) if azs]
    lin_branches, tf_branches, tf_fg_branches = [], [], []
    for i in multi_idx:
        s, azs = stereos[i], peaks[i]
        lin_b = [
            (np.cos(np.radians(np.clip(az, -90, 90) + 90) * 0.5) * s[:, 0]
             + np.sin(np.radians(np.clip(az, -90, 90) + 90) * 0.5) * s[:, 1])
            for az in azs
        ]
        tf_b = [w[:, 0] for w in separate_stereo_tf(s, sr, azs)]
        lin_branches.append(lin_b)
        tf_branches.append(tf_b)
        tf_fg_branches.append([extract_foreground_wiener(w, sr) for w in tf_b])

    p_lin = p_orig_mono.copy()
    p_tf = p_orig_mono.copy()
    p_tf_fg = p_fg.copy()
    if multi_idx:
        p_lin_m = _agg_max_probs(adapter, lin_branches, sr)
        p_tf_m = _agg_max_probs(adapter, tf_branches, sr)
        p_tffg_m = _agg_max_probs(adapter, tf_fg_branches, sr)
        for row_j, orig_i in enumerate(multi_idx):
            p_lin[orig_i] = p_lin_m[row_j]
            p_tf[orig_i] = p_tf_m[row_j]
            p_tf_fg[orig_i] = p_tffg_m[row_j]

    p_fuse = 0.5 * p_orig_mono + 0.5 * p_fg
    p_both_fuse = 0.5 * p_tf + 0.5 * p_tf_fg

    out = {}
    for mode_name, probs in (
        ("off_lin", p_lin),
        ("spatial_tf", p_tf),
        ("wiener_fg", p_fg),
        ("wiener_fuse", p_fuse),
        ("both_fg", p_tf_fg),
        ("both_fuse", p_both_fuse),
    ):
        m_cond = {}
        for cnd in ("single", "bg", "multi"):
            mask = conds == cnd
            m_cond[cnd] = {
                "acc": round(compute_top1(probs[mask], y[mask]), 4),
                "f1": round(compute_macro_f1(probs[mask], y[mask]), 4),
            }
            if cnd == "multi":
                m_cond[cnd]["recall"] = round(compute_multi_recall(probs, y, mask), 4)
        m_cond["overall_acc"] = round(compute_top1(probs, y), 4)
        m_cond["overall_f1"] = round(compute_macro_f1(probs, y), 4)
        out[mode_name] = m_cond
    return out


def build_surround_overlap_dataset():
    """Create 90 2-source and 90 3-source 7.1 overlapping scenes from collect_test clean45 WAVs."""
    d = pd.read_csv(ME / "diagnosis" / "surround71" / "collect_test" / "labels.csv")
    d = d[d.clean45].reset_index(drop=True)
    clips, labels = [], []
    base = ME / "diagnosis" / "surround71" / "collect_test" / "clips"
    sr_ref = 48000
    for r in d.itertuples():
        x, sr = sf.read(str(base / r.file), dtype="float32", always_2d=True)
        sr_ref = sr
        a0 = int(round(0.25 * sr))
        m = np.zeros(sr, dtype=np.float32)
        seg = x[a0:a0 + sr].mean(axis=1)
        m[:len(seg)] = seg
        # Normalize RMS slightly so mixtures have realistic +/-3 dB balance
        rms = float(np.sqrt(np.mean(m ** 2)) + 1e-9)
        clips.append(m / max(rms, 1e-3) * 0.1)
        labels.append(r.cls)

    rng = np.random.default_rng(77)
    scenes = []
    for n_src, az_pool in (
        (2, [(-90.0, 90.0), (-45.0, 120.0), (-135.0, 45.0), (0.0, 150.0)]),
        (3, [(-90.0, 0.0, 90.0), (-135.0, 30.0, 135.0), (-60.0, 60.0, 180.0)]),
    ):
        for s_i in range(90):
            idxs = rng.choice(len(clips), size=n_src, replace=False)
            while len({labels[k] for k in idxs}) < n_src:
                idxs = rng.choice(len(clips), size=n_src, replace=False)
            azs = az_pool[s_i % len(az_pool)]
            mix = np.zeros((sr_ref, 8), dtype=np.float32)
            refs = []
            for k, az in zip(idxs, azs):
                mix += pan_71(clips[k], az)
                refs.append((clips[k], az, labels[k]))
            scenes.append({"n_src": n_src, "mix": mix, "refs": refs, "sr": sr_ref})
    return scenes


def eval_surround_overlap(adapter, scenes: list[dict]) -> dict:
    lin_snrs, tf_snrs = [], []
    lin_branches, tf_branches, gt_sets = [], [], []
    for sc in scenes:
        mix, sr, refs = sc["mix"], sc["sr"], sc["refs"]
        det_peaks = [az for az, _ in surround_peaks(mix, sr)]
        az_use = det_peaks if len(det_peaks) >= 2 else [az for _, az, _ in refs]

        lin_s = [steer(mix, az)[:, 0] for az in az_use]
        tf_s = [w[:, 0] for w in separate_surround_tf(mix, sr, az_use)]
        lin_branches.append(lin_s)
        tf_branches.append(tf_s)

        y = np.zeros(N_CLASSES, dtype=np.float32)
        for ref_wav, ref_az, ref_cls in refs:
            y[CLS_TO_IDX[ref_cls]] = 1.0
            # Match nearest detected azimuth for SNR check
            best_j = min(range(len(az_use)), key=lambda j: abs((az_use[j] - ref_az + 180.0) % 360.0 - 180.0))
            lin_snrs.append(snr_db(ref_wav, lin_s[best_j]))
            tf_snrs.append(snr_db(ref_wav, tf_s[best_j]))
        gt_sets.append(y)

    Y = np.stack(gt_sets)
    p_lin = _agg_max_probs(adapter, lin_branches, scenes[0]["sr"])
    p_tf = _agg_max_probs(adapter, tf_branches, scenes[0]["sr"])
    mask_all = np.ones(len(Y), dtype=bool)
    return {
        "n_scenes": len(scenes),
        "lin_snr_db": round(float(np.mean(lin_snrs)), 3),
        "tf_snr_db": round(float(np.mean(tf_snrs)), 3),
        "lin_top1": round(compute_top1(p_lin, Y), 4),
        "tf_top1": round(compute_top1(p_tf, Y), 4),
        "lin_multi_recall": round(compute_multi_recall(p_lin, Y, mask_all), 4),
        "tf_multi_recall": round(compute_multi_recall(p_tf, Y, mask_all), 4),
        "lin_macro_f1": round(compute_macro_f1(p_lin, Y), 4),
        "tf_macro_f1": round(compute_macro_f1(p_tf, Y), 4),
    }


def eval_real_session(adapter, gcc, wav, sr, t0, ue_records, spatial_sep: bool, bg_sub: bool, bg_mode: str = "fuse") -> dict:
    cfg = load_config(None)
    cfg.spatial_separation = spatial_sep
    cfg.bg_subtraction = bg_sub
    cfg.bg_sub_mode = bg_mode
    analyzer = Analyzer(adapter, gcc, "gcc_phat", cfg)
    windower = Windower(hop_s=cfg.hop_s)
    block_n = int(round(0.1 * sr))
    model_records = []
    win_idx = 0
    for off in range(0, len(wav), block_n):
        blk = wav[off:off + block_n]
        if len(blk) == 0:
            break
        for win in windower.push(blk, sr):
            t = win_idx * windower.hop_s
            win_idx += 1
            mode, events = analyzer.process(win, sr, t)
            msg = json.loads(encode(events, mode, t).decode("utf-8"))
            model_records.append({"recv": t0 + t + 1.0, "msg": msg})
    res = compare(sorted(ue_records + model_records, key=lambda r: r["recv"]), window_s=1.0, max_az_err=30.0)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k != "per_class"}


def bench_dsp() -> dict:
    rng = np.random.default_rng(0)
    sr = 48000
    st = rng.normal(0, 0.1, (sr, 2)).astype(np.float32)
    su = rng.normal(0, 0.1, (sr, 8)).astype(np.float32)
    mo = rng.normal(0, 0.1, sr).astype(np.float32)
    bg = np.ones(513, dtype=np.float32) * 1e-4

    def timeit(fn, iters=30):
        for _ in range(3):
            fn()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        return round((time.perf_counter() - t0) / iters * 1000.0, 3)

    return {
        "stereo_tf_2src_ms": timeit(lambda: separate_stereo_tf(st, sr, [-45.0, 60.0])),
        "stereo_tf_3src_ms": timeit(lambda: separate_stereo_tf(st, sr, [-60.0, 0.0, 60.0])),
        "surround_tf_2src_ms": timeit(lambda: separate_surround_tf(su, sr, [-90.0, 90.0])),
        "surround_tf_3src_ms": timeit(lambda: separate_surround_tf(su, sr, [-90.0, 0.0, 90.0])),
        "wiener_fg_ms": timeit(lambda: extract_foreground_wiener(mo, sr, bg_spectrum=bg)),
    }


def main():
    dsp = bench_dsp()
    print(f"DSP micro-bench: {dsp}", flush=True)

    gcc = load_adapter("gcc_phat", ME, "cpu")
    d_bin = load_stereo_test2(ME / "data_test2_binaural", gcc)
    d_pan = load_stereo_test2(ME / "data_test2_pan", gcc)
    sur_scenes = build_surround_overlap_dataset()

    meta = json.loads((MAP_DIR / "loopback.wav.json").read_text(encoding="utf-8"))
    t0 = float(meta["t0"])
    wav_map, sr_map = sf.read(str(MAP_DIR / "loopback.wav"), dtype="float32", always_2d=True)
    ue_records = [
        json.loads(line)
        for line in (MAP_DIR / "session.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("msg", {}).get("src") == "ue"
    ]

    report = {"dsp_ms": dsp, "models": {}}
    for clf_name in ("head_efficientat_mn10_game", "head_gpu_ensemble"):
        print(f"\n=== Benchmarking {clf_name} ===", flush=True)
        ad = load_adapter(clf_name, ME, DEVICE)
        bin_res = eval_stereo_modes(ad, d_bin)
        pan_res = eval_stereo_modes(ad, d_pan)
        sur_res = eval_surround_overlap(ad, sur_scenes)

        sess_res = {}
        for tag, sp, bg, bm in (
            ("off", False, False, "fuse"),
            ("spatial_tf", True, False, "fuse"),
            ("wiener_fg", False, True, "fg_only"),
            ("wiener_fuse", False, True, "fuse"),
            ("both_fuse", True, True, "fuse"),
        ):
            sess_res[tag] = eval_real_session(ad, gcc, wav_map, sr_map, t0, ue_records, sp, bg, bm)

        report["models"][clf_name] = {
            "binaural": bin_res,
            "pan": pan_res,
            "surround_71": sur_res,
            "real_session": sess_res,
        }
        print("Binaural summary:", json.dumps(bin_res), flush=True)
        print("Pan summary:     ", json.dumps(pan_res), flush=True)
        print("Surround 7.1:    ", json.dumps(sur_res), flush=True)
        print("Real session:    ", json.dumps(sess_res), flush=True)

        del ad
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out_path = ME / "diagnosis" / "gpu_separation_ab.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved full A/B report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
