"""Comprehensive v4 Benchmark across all 9 upgrades -> `v4_all9_ab.json`.

Parts:
  A. #8 GPU Acceleration: Eager BF16 vs torch.compile(backend='cudagraphs') vs Manual CUDAGraph
     across `head_strong_ensemble`, `frame_stereo_seld_v2`, and `spatial_tse` (k=1, k=3, max abs diff).
  B. #6/#5 Stereo v4: `frame_stereo_seld_v2` vs `v1` + `head_strong_hybrid_seld(v1/v2)` + `SpatialTSE` vs DSP.
  C. #2/#3/#4 7.1 Surround & Real-UE Domain Adaptation:
     - `data71` (600 scenes / 904 events): heuristic vs `frame_surround71_seld` (synth) vs `head_surround71_hybrid(use_ue_seld=False)`
     - Real 8ch `surround71/collect_test` (315 events / 720s): synth vs UE SELD vs 7.1 Hybrid (UE) + 8ch streaming UDP replay smoke test.
  D. #1 Causal Streaming Sweep (`causal_frames in {0, 2, 4, 6}`) on `data_val` & `collect_map` (fair 180s).
"""
import gc
import json
import os
import socket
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
from eval_2026_seld_ab import (  # noqa: E402
    bench_adapter_pair,
    load_stereo_scene_split,
    results_to_probs,
    run_batch,
    score_test2_joint,
)
from eval_gpu_classifier import (  # noqa: E402
    compute_macro_f1,
    compute_multi_recall,
    compute_top1,
    load_collect_test,
)
from eval_v3_comprehensive import CLASS_MAP_14, CLASSES_14, _scores_14, eval_data71, load_data71, run_collect_map  # noqa: E402
from evaluate import ang_err, match  # noqa: E402
from halo_analyzer.__main__ import load_config  # noqa: E402
from halo_analyzer.adapters import as_list, load_adapter  # noqa: E402
from halo_analyzer.audio import Windower  # noqa: E402
from halo_analyzer.models.frame_stereo_seld_v2 import Adapter as StereoV2Adapter  # noqa: E402
from halo_analyzer.models.frame_surround71_seld import Adapter as Surround71Adapter  # noqa: E402
from halo_analyzer.models.head_strong_ensemble import Adapter as StrongEnsAdapter  # noqa: E402
from halo_analyzer.models.head_strong_hybrid_seld import Adapter as StrongHybridAdapter  # noqa: E402
from halo_analyzer.models.head_surround71_hybrid import Adapter as SurroundHybridAdapter  # noqa: E402
from halo_analyzer.models.spatial_tse import Adapter as SpatialTSEAdapter  # noqa: E402
from halo_analyzer.pipeline import Analyzer  # noqa: E402
from halo_analyzer.protocol import Sender, encode  # noqa: E402
from train_2026_frame_seld import load_val_data_and_zt  # noqa: E402
from train_neural_separator import load_stem_pools  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAP_DIR = ME / "diagnosis" / "surround71" / "collect_map"
CT71_DIR = ME / "diagnosis" / "surround71" / "collect_test"


def _bench_fn(fn, iters: int = 25) -> float:
    for _ in range(5):
        fn()
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return round(float(np.median(ts)), 3)


def part_a_gpu_accel() -> dict:
    """#8 Benchmark Eager BF16 vs torch.compile(backend='cudagraphs') vs Manual CUDAGraph."""
    print("\n=== Part A: #8 GPU Acceleration (Eager vs torch.compile(cudagraphs) vs Manual CUDAGraph) ===", flush=True)
    out = {}
    if DEVICE != "cuda":
        return {"skipped": "CUDA unavailable"}

    # 1. StrongEnsemble
    ens_e = StrongEnsAdapter(device=DEVICE, use_cuda_graph=False)
    ens_g = StrongEnsAdapter(device=DEVICE, use_cuda_graph=True)
    rng = np.random.default_rng(1)
    x1 = [rng.normal(0, 0.2, (48000, 2)).astype(np.float32)]
    x3 = [rng.normal(0, 0.2, (48000, 2)).astype(np.float32) for _ in range(3)]
    pe1 = ens_e.predict_probs_batch(x1, 48000)
    pg1 = ens_g.predict_probs_batch(x1, 48000)
    diff_g = float(np.max(np.abs(pe1 - pg1)))

    # Compile inner modules with backend='cudagraphs'
    ens_c = StrongEnsAdapter(device=DEVICE, use_cuda_graph=False)
    ens_c.eat.encode = torch.compile(ens_c.eat.encode, backend="cudagraphs")
    ens_c.mn = torch.compile(ens_c.mn, backend="cudagraphs")
    ens_c.head = torch.compile(ens_c.head, backend="cudagraphs")
    try:
        pc1 = ens_c.predict_probs_batch(x1, 48000)
        ens_c.predict_probs_batch(x3, 48000)
        diff_c = float(np.max(np.abs(pe1 - pc1)))
        comp_k1 = _bench_fn(lambda: ens_c.predict_probs_batch(x1, 48000))
        comp_k3 = _bench_fn(lambda: ens_c.predict_probs_batch(x3, 48000))
    except Exception as exc:
        diff_c, comp_k1, comp_k3 = float("nan"), None, None
        print(f"  StrongEnsemble compile fallback: {exc}", flush=True)

    out["head_strong_ensemble"] = {
        "eager_k1_ms": _bench_fn(lambda: ens_e.predict_probs_batch(x1, 48000)),
        "eager_k3_ms": _bench_fn(lambda: ens_e.predict_probs_batch(x3, 48000)),
        "manual_graph_k1_ms": _bench_fn(lambda: ens_g.predict_probs_batch(x1, 48000)),
        "manual_graph_k3_ms": _bench_fn(lambda: ens_g.predict_probs_batch(x3, 48000)),
        "manual_graph_max_diff": round(diff_g, 6),
        "compile_cudagraphs_k1_ms": comp_k1,
        "compile_cudagraphs_k3_ms": comp_k3,
        "compile_max_diff": None if np.isnan(diff_c) else round(diff_c, 6),
    }
    del ens_e, ens_g, ens_c
    gc.collect()
    torch.cuda.empty_cache()

    # 2. FrameStereoSELDV2
    v2_e = StereoV2Adapter(device=DEVICE, use_cuda_graph=False)
    v2_g = StereoV2Adapter(device=DEVICE, use_cuda_graph=True)
    re1 = v2_e.predict_batch(x1, 48000)
    rg1 = v2_g.predict_batch(x1, 48000)
    diff_v2_g = max(abs(re1[0][0]["scores"][c] - rg1[0][0]["scores"][c]) for c in CLASSES)

    v2_c = StereoV2Adapter(device=DEVICE, use_cuda_graph=False)
    v2_c.model = torch.compile(v2_c.model, backend="cudagraphs")
    try:
        rc1 = v2_c.predict_batch(x1, 48000)
        v2_c.predict_batch(x3, 48000)
        diff_v2_c = max(abs(re1[0][0]["scores"][c] - rc1[0][0]["scores"][c]) for c in CLASSES)
        v2_c_k1 = _bench_fn(lambda: v2_c.predict_batch(x1, 48000))
        v2_c_k3 = _bench_fn(lambda: v2_c.predict_batch(x3, 48000))
    except Exception as exc:
        diff_v2_c, v2_c_k1, v2_c_k3 = float("nan"), None, None
        print(f"  FrameStereoSELDV2 compile fallback: {exc}", flush=True)

    out["frame_stereo_seld_v2"] = {
        "eager_k1_ms": _bench_fn(lambda: v2_e.predict_batch(x1, 48000)),
        "eager_k3_ms": _bench_fn(lambda: v2_e.predict_batch(x3, 48000)),
        "manual_graph_k1_ms": _bench_fn(lambda: v2_g.predict_batch(x1, 48000)),
        "manual_graph_k3_ms": _bench_fn(lambda: v2_g.predict_batch(x3, 48000)),
        "manual_graph_max_diff": round(diff_v2_g, 6),
        "compile_cudagraphs_k1_ms": v2_c_k1,
        "compile_cudagraphs_k3_ms": v2_c_k3,
        "compile_max_diff": None if np.isnan(diff_v2_c) else round(diff_v2_c, 6),
    }
    del v2_e, v2_g, v2_c
    gc.collect()
    torch.cuda.empty_cache()

    # 3. SpatialTSE
    t_e = SpatialTSEAdapter(device=DEVICE, use_cuda_graph=False)
    t_g = SpatialTSEAdapter(device=DEVICE, use_cuda_graph=True)
    te1 = t_e.extract_batch(x1[0], 48000, [-35.0])[0]
    tg1 = t_g.extract_batch(x1[0], 48000, [-35.0])[0]
    diff_t_g = float(np.max(np.abs(te1 - tg1)))

    t_c = SpatialTSEAdapter(device=DEVICE, use_cuda_graph=False)
    t_c.model.unet = torch.compile(t_c.model.unet, backend="cudagraphs")
    try:
        tc1 = t_c.extract_batch(x1[0], 48000, [-35.0])[0]
        t_c.extract_batch(x1[0], 48000, [-35.0, 0.0, 35.0])
        diff_t_c = float(np.max(np.abs(te1 - tc1)))
        tc_k1 = _bench_fn(lambda: t_c.extract_batch(x1[0], 48000, [-35.0]))
        tc_k3 = _bench_fn(lambda: t_c.extract_batch(x1[0], 48000, [-35.0, 0.0, 35.0]))
    except Exception as exc:
        diff_t_c, tc_k1, tc_k3 = float("nan"), None, None
        print(f"  SpatialTSE compile fallback: {exc}", flush=True)

    out["spatial_tse"] = {
        "eager_k1_ms": _bench_fn(lambda: t_e.extract_batch(x1[0], 48000, [-35.0])),
        "eager_k3_ms": _bench_fn(lambda: t_e.extract_batch(x1[0], 48000, [-35.0, 0.0, 35.0])),
        "manual_graph_k1_ms": _bench_fn(lambda: t_g.extract_batch(x1[0], 48000, [-35.0])),
        "manual_graph_k3_ms": _bench_fn(lambda: t_g.extract_batch(x1[0], 48000, [-35.0, 0.0, 35.0])),
        "manual_graph_max_diff": round(diff_t_g, 6),
        "compile_cudagraphs_k1_ms": tc_k1,
        "compile_cudagraphs_k3_ms": tc_k3,
        "compile_max_diff": None if np.isnan(diff_t_c) else round(diff_t_c, 6),
    }
    del t_e, t_g, t_c
    gc.collect()
    torch.cuda.empty_cache()
    print(json.dumps(out, indent=2), flush=True)
    return out


def part_b_stereo(val_data, val_a, zt_a, splits, col, wav_map, sr_map, t0, ue_records) -> dict:
    print("\n=== Part B: #6 Stereo Frame-SELD v2 vs v1 & #5 SpatialTSE ===", flush=True)
    out = {}
    for name, adp in (
        ("frame_stereo_seld_v1", load_adapter("frame_stereo_seld", ME, DEVICE)),
        ("frame_stereo_seld_v2", StereoV2Adapter(device=DEVICE)),
        ("head_strong_hybrid_seld_v1", StrongHybridAdapter(device=DEVICE, seld_version="v1")),
        ("head_strong_hybrid_seld_v2", StrongHybridAdapter(device=DEVICE, seld_version="v2")),
    ):
        th_vec = np.array([float(adp.recommended_thresholds[c]) for c in CLASSES], dtype=np.float32)
        p_val = results_to_probs(run_batch(adp, val_a, 32000, bs=3))
        p_zt = results_to_probs(run_batch(adp, zt_a, 32000, bs=3))
        p1 = results_to_probs(run_batch(adp, col["clips_1s"], col["sr"], bs=3))
        p025 = results_to_probs(run_batch(adp, col["clips_025s"], col["sr"], bs=3))
        t2_res = {}
        for sname, sdata in splits.items():
            r2 = run_batch(adp, sdata["stereos"], sdata["sr"], bs=3)
            t2_res[sname] = score_test2_joint(r2, None, sdata, th_vec)
        out[name] = {
            "val": {
                "top1": round(compute_top1(p_val, val_data["y"]), 4),
                "macro_f1": round(compute_macro_f1(p_val, val_data["y"], th_vec), 4),
                "zt_fpr": round(float((p_zt >= th_vec).any(axis=1).mean()), 4),
            },
            "test2": t2_res,
            "collect_test": {
                "top1_1s": round(compute_top1(p1, col["y"]), 4),
                "top1_025s": round(compute_top1(p025, col["y"]), 4),
            },
            "bench": bench_adapter_pair(adp, adp),
        }
        print(f"  {name}: val={out[name]['val']} ct={out[name]['collect_test']} t2_bin={out[name]['test2']['binaural']}", flush=True)
        del adp
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    tse_ab_path = ME / "diagnosis" / "spatial_tse_ab.json"
    if tse_ab_path.is_file():
        out["spatial_tse_vs_dsp"] = json.loads(tse_ab_path.read_text(encoding="utf-8"))
    return out


def part_c_surround71_and_udp() -> dict:
    print("\n=== Part C: #2/#3/#4 7.1 Hybrid + UE Adaptation + 8ch UDP Replay Smoke Test ===", flush=True)
    out = {}
    d71 = load_data71()
    base_d71 = eval_data71(d71)

    # Pure-synth 7.1 Hybrid on data71 (use_ue_seld=False -> zero leakage!)
    h71_syn = SurroundHybridAdapter(device=DEVICE, use_ue_seld=False)
    th_14_map = {}
    for k, v in h71_syn.recommended_thresholds.items():
        c14 = CLASS_MAP_14.get(k, k)
        th_14_map[c14] = min(th_14_map.get(c14, float(v)), float(v))
    th_14 = np.array([th_14_map.get(c, 0.4) for c in CLASSES_14], dtype=np.float32)
    raw = run_batch(h71_syn, d71["clips"], d71["sr"], bs=3)
    probs = np.array([_scores_14(r[0].get("scores")) for r in raw], dtype=np.float32)
    preds = [
        [{"class": CLASS_MAP_14.get(x.get("class"), x.get("class")), "azimuth": x.get("azimuth"), "distance": x.get("distance")} for x in r]
        for r in raw
    ]
    conds, y, gts_list, non_dry = d71["conds"], d71["y"], d71["gts"], d71["non_dry"]
    h71_d71 = {
        "single_acc": round(compute_top1(probs[conds == "single"], y[conds == "single"]), 4),
        "bg_acc": round(compute_top1(probs[conds == "bg"], y[conds == "bg"]), 4),
        "multi_acc": round(compute_top1(probs[conds == "multi"], y[conds == "multi"]), 4),
        "overall_acc": round(compute_top1(probs, y), 4),
        "macro_f1": round(compute_macro_f1(probs, y, th_14), 4),
        "multi_recall": round(compute_multi_recall(probs, y, conds == "multi", th_14), 4),
    }
    s_errs, m_errs, d_errs = [], [], []
    for i, gts in enumerate(gts_list):
        assign = match(preds[i], gts)
        is_m = len(gts) > 1
        for gi, gt in enumerate(gts):
            pi = assign[gi]
            if pi is not None and preds[i][pi].get("azimuth") is not None:
                err = float(ang_err(preds[i][pi]["azimuth"], gt["azimuth"]))
                (m_errs if is_m else s_errs).append(err)
                if non_dry[i] and preds[i][pi].get("distance") is not None:
                    d_errs.append(abs(float(preds[i][pi]["distance"]) - gt["distance"]))
    h71_d71["single_az_mae_360"] = round(float(np.mean(s_errs)), 2)
    h71_d71["multi_az_mae_360"] = round(float(np.mean(m_errs)), 2)
    h71_d71["dist_mae"] = round(float(np.mean(d_errs)), 2)
    out["data71"] = {**base_d71, "head_surround71_hybrid_synth": h71_d71}
    del h71_syn
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # Real 8ch surround71/collect_test clip-level A/B + 8ch streaming UDP replay smoke test
    df = pd.read_csv(CT71_DIR / "labels.csv")
    meta = json.loads((CT71_DIR / "loopback.wav.json").read_text(encoding="utf-8"))
    t0 = float(meta["t0"])
    x8, sr8 = sf.read(str(CT71_DIR / "loopback.wav"), dtype="float32", always_2d=True)
    dur = len(x8) / float(sr8)
    c2i = {c: i for i, c in enumerate(CLASSES)}
    wins, ys, azs, dists = [], [], [], []
    for r in df.itertuples():
        s = float(r.start) - t0
        if 0.05 <= s <= dur - 1.0:
            i0 = int(round((s - 0.05) * sr8))
            wins.append(x8[i0:i0 + sr8])
            yv = np.zeros(len(CLASSES), dtype=np.float32)
            yv[c2i[r.cls]] = 1.0
            ys.append(yv)
            azs.append(float(r.az))
            dists.append(float(r.dist_m))
    Y8 = np.stack(ys)

    ct_res = {}
    for label, adp in (
        ("frame_surround71_seld_synth", Surround71Adapter(device=DEVICE, ckpt_path=ME / "weights" / "frame_surround71_seld.pt")),
        ("frame_surround71_seld_ue", Surround71Adapter(device=DEVICE, ckpt_path=ME / "weights" / "frame_surround71_seld_ue.pt")),
        ("head_surround71_hybrid_synth", SurroundHybridAdapter(device=DEVICE, use_ue_seld=False)),
        ("head_surround71_hybrid_ue", SurroundHybridAdapter(device=DEVICE, use_ue_seld=True)),
    ):
        res = run_batch(adp, wins, sr8, bs=3)
        pr = results_to_probs(res)
        p_az = np.array([r[0]["azimuth"] for r in res], dtype=np.float32)
        p_d = [r[0].get("distance") for r in res]
        d_mae = float(np.mean([abs(float(pd_i) - gd) for pd_i, gd in zip(p_d, dists) if pd_i is not None]))
        ct_res[label] = {
            "n": len(wins),
            "top1": round(compute_top1(pr, Y8), 4),
            "macro_f1": round(compute_macro_f1(pr, Y8, adp.thresholds), 4),
            "az_mae_360": round(float(np.mean([ang_err(a, b) for a, b in zip(p_az, azs)])), 2),
            "dist_mae": round(d_mae, 2),
        }
        if label != "head_surround71_hybrid_ue":
            del adp
            gc.collect()
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
        else:
            hyb_ue = adp

    out["collect_test_8ch_clips"] = ct_res

    # Real 8ch UDP replay smoke test over surround71/collect_test/loopback.wav (first 120s for fast E2E verification)
    ue_records = [
        json.loads(line)
        for line in (CT71_DIR / "session.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("msg", {}).get("src") == "ue"
    ]
    cfg = load_config(None)
    cfg.streaming_mode = True
    cfg.stream_causal_frames = 4
    cfg.hop_s = 0.1
    an = Analyzer(hyb_ue, hyb_ue, "head_surround71_hybrid", cfg)
    windower = Windower(hop_s=0.1)
    block_n = int(0.1 * sr8)
    n_smoke = min(len(x8), int(120.0 * sr8))

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    sock.settimeout(0.5)
    udp_port = sock.getsockname()[1]
    udp_received = []
    model_records = []
    hop_ms = []
    win_idx = 0
    with Sender([udp_port]) as sender:
        for off in range(0, n_smoke, block_n):
            blk = x8[off:off + block_n]
            for win in windower.push(blk, sr8):
                t = win_idx * windower.hop_s
                win_idx += 1
                ts0 = time.perf_counter()
                mode, evs = an.process(win, sr8, t)
                hop_ms.append((time.perf_counter() - ts0) * 1000.0)
                sender.send(encode(evs, mode, t))
                raw_pkt, _ = sock.recvfrom(65535)
                msg = json.loads(raw_pkt.decode("utf-8"))
                udp_received.append(msg)
                model_records.append({"recv": t0 + t + 1.0, "msg": msg})
    sock.close()

    cutoff = t0 + n_smoke / float(sr8)
    ue_sub = [r for r in ue_records if r["recv"] <= cutoff]
    cmp_res = compare(sorted(ue_sub + model_records, key=lambda r: r["recv"]), window_s=1.0, max_az_err=35.0)
    evt_msgs = [m for m in udp_received if m.get("events")]
    out["collect_test_8ch_udp_smoke_120s"] = {
        "udp_packets": len(udp_received),
        "packets_with_events": len(evt_msgs),
        "all_mode_surround": all(m.get("mode") == "surround" for m in udp_received),
        "all_fb_1": all(abs(float(e.get("fb", 0.0)) - 1.0) < 1e-6 for m in evt_msgs for e in m["events"]),
        "recall": round(cmp_res["recall"], 4),
        "precision": round(cmp_res["precision"], 4),
        "f1": round(cmp_res["f1"], 4),
        "class_acc": round(cmp_res["class_acc"], 4),
        "az_mae": round(cmp_res["az_mae"], 2),
        "mean_hop_ms": round(float(np.mean(hop_ms)), 2),
    }
    del hyb_ue
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    print(json.dumps(out, indent=2), flush=True)
    return out


def part_d_causal_sweep(val_data, val_a, wav_map, sr_map, t0, ue_records) -> dict:
    print("\n=== Part D: #1 Causal Streaming Sweep (causal_frames in {0, 2, 4, 6}) ===", flush=True)
    out = {}
    seld_v2 = StereoV2Adapter(device=DEVICE)
    for cf in (0, 2, 4, 6):
        seld_v2.set_causal_frames(cf)
        pv = results_to_probs(run_batch(seld_v2, val_a, 32000, bs=3))
        th_v = np.array([float(seld_v2.recommended_thresholds[c]) for c in CLASSES], dtype=np.float32)

        cfg = load_config(None)
        cfg.streaming_mode = True
        cfg.stream_causal_frames = cf
        cfg.emit_pending = True
        cfg.hop_s = 0.1
        an = Analyzer(seld_v2, seld_v2, "frame_stereo_seld_v2", cfg)
        windower = Windower(hop_s=0.1)
        block_n = int(0.1 * sr_map)
        model_records, hop_ms, n_pending = [], [], 0
        win_idx = 0
        for off in range(0, len(wav_map), block_n):
            blk = wav_map[off:off + block_n]
            for win in windower.push(blk, sr_map):
                t = win_idx * windower.hop_s
                win_idx += 1
                ts0 = time.perf_counter()
                mode, evs = an.process(win, sr_map, t)
                hop_ms.append((time.perf_counter() - ts0) * 1000.0)
                n_pending += sum(1 for e in evs if e.pending)
                msg = json.loads(encode(evs, mode, t).decode("utf-8"))
                model_records.append({"recv": t0 + t + 1.0, "msg": msg})
        cutoff = t0 + len(wav_map) / float(sr_map)
        ue_180 = [r for r in ue_records if r["recv"] <= cutoff]
        mod_180 = [r for r in model_records if r["recv"] <= cutoff]
        c_res = compare(sorted(ue_180 + mod_180, key=lambda r: r["recv"]), window_s=1.0, max_az_err=30.0)
        out[f"cf_{cf}"] = {
            "val_top1": round(compute_top1(pv, val_data["y"]), 4),
            "val_mf1": round(compute_macro_f1(pv, val_data["y"], th_v), 4),
            "collect_map_fair180_f1": round(c_res["f1"], 4),
            "collect_map_fair180_recall": round(c_res["recall"], 4),
            "collect_map_fair180_precision": round(c_res["precision"], 4),
            "collect_map_fair180_class_acc": round(c_res["class_acc"], 4),
            "collect_map_latency_ms": round(c_res["latency_ms_median"], 1),
            "pending_emitted": n_pending,
            "mean_hop_ms": round(float(np.mean(hop_ms)), 2),
        }
        print(f"  cf={cf}: {out[f'cf_{cf}']}", flush=True)
    del seld_v2
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    return out


def main():
    _, _, _, _, _, _, bg_w, bg_l = load_stem_pools()
    val_data = load_val_data_and_zt(bg_w[::5], bg_l[::5])
    val_a = [st.numpy().T for st in val_data["stereo"]]
    zt_a = [st.numpy().T for st in val_data["zt_stereo"]]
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

    report = {
        "part_a_gpu_accel": part_a_gpu_accel(),
        "part_b_stereo_v4": part_b_stereo(val_data, val_a, zt_a, splits, col, wav_map, sr_map, t0, ue_records),
        "part_c_surround71_and_udp": part_c_surround71_and_udp(),
        "part_d_causal_sweep": part_d_causal_sweep(val_data, val_a, wav_map, sr_map, t0, ue_records),
    }
    dom_path = ME / "diagnosis" / "domain_adapt_results.json"
    if dom_path.is_file():
        report["domain_adapt_summary"] = json.loads(dom_path.read_text(encoding="utf-8"))

    out_path = ME / "diagnosis" / "v4_all9_ab.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved comprehensive v4 report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
