"""Comprehensive M1-M4 Benchmark (`v3_comprehensive_ab.json`).

Covers:
  - #1 Strongest Stereo Tier (`head_strong_ensemble`, `head_strong_hybrid_seld`) vs baselines
  - #3 Native 7.1 (8ch) Frame SELD (`frame_surround71_seld`) vs heuristic `surround_peaks + steer` on `data71` (600 scenes / 904 events)
  - #4A End-to-End Streaming Mode (`--streaming` hop=0.1 & 0.05) vs `OnsetGate` on `collect_map` (fair 180s + full 214s)
  - #4B Joint Separation-SED (`--jss`) vs Stage 2 `neural_sep` vs unseparated on `data_test2_* multi` & `collect_map`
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
from compare_streams import _onsets, compare  # noqa: E402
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
from evaluate import ang_err, match  # noqa: E402
from halo_analyzer.__main__ import load_config  # noqa: E402
from halo_analyzer.adapters import as_list, load_adapter  # noqa: E402
from halo_analyzer.audio import Windower  # noqa: E402
from halo_analyzer.models.jss_separator import JointSeparatorSED  # noqa: E402
from halo_analyzer.models.neural_separator import NeuralSeparator  # noqa: E402
from halo_analyzer.pipeline import Analyzer  # noqa: E402
from halo_analyzer.protocol import encode  # noqa: E402
from halo_analyzer.surround import steer, surround_peaks  # noqa: E402
from train_2026_frame_seld import load_val_data_and_zt  # noqa: E402
from train_neural_separator import load_stem_pools  # noqa: E402

N_CLASSES = len(CLASSES)
CLS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
MAP_DIR = ME / "diagnosis" / "surround71" / "collect_map"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def run_collect_map(clf, spa, spa_name: str, wav, sr, t0, ue_records, *, streaming: bool = False, hop_s: float = 0.1, separator=None, spatial_sep: bool = True) -> dict:
    cfg = load_config(None)
    cfg.streaming_mode = streaming
    cfg.hop_s = hop_s
    cfg.spatial_separation = spatial_sep
    if separator is not None:
        cfg.neural_separation = True
    analyzer = Analyzer(clf, spa, spa_name, cfg, separator=separator)
    windower = Windower(hop_s=cfg.hop_s)
    block_n = int(round(hop_s * sr))
    model_records, hop_ms = [], []
    win_idx = 0
    for off in range(0, len(wav), block_n):
        blk = wav[off:off + block_n]
        if len(blk) == 0:
            break
        for win in windower.push(blk, sr):
            t = win_idx * windower.hop_s
            win_idx += 1
            ts = time.perf_counter()
            mode, events = analyzer.process(win, sr, t)
            hop_ms.append((time.perf_counter() - ts) * 1000.0)
            msg = json.loads(encode(events, mode, t).decode("utf-8"))
            model_records.append({"recv": t0 + t + 1.0, "msg": msg})

    cutoff = t0 + len(wav) / float(sr)
    ue_180 = [r for r in ue_records if r["recv"] <= cutoff]
    mod_180 = [r for r in model_records if r["recv"] <= cutoff]
    mh = float(np.mean(hop_ms))

    def score_slice(us, ms):
        res = compare(sorted(us + ms, key=lambda r: r["recv"]), window_s=1.0, max_az_err=30.0)
        pc = res["per_class"]
        absent_fps = sum(int(v["n_pred"]) for v in pc.values() if v["n_truth"] == 0)
        tot_correct = sum(int(v["n_correct"]) for v in pc.values())
        matched_excl = sum(int(v["n_matched"]) for k, v in pc.items() if k != "Other")
        return {
            "n_matched": res["n_matched"],
            "recall": round(res["recall"], 4),
            "precision": round(res["precision"], 4),
            "f1": round(res["f1"], 4),
            "class_acc": round(res["class_acc"], 4),
            "class_acc_excl_other": round(tot_correct / matched_excl if matched_excl else float("nan"), 4),
            "absent_class_fps": absent_fps,
            "az_mae": round(res["az_mae"], 2),
            "dist_bin_acc": round(res["dist_bin_acc"], 4),
            "latency_ms_median": round(res["latency_ms_median"], 1),
            "mean_hop_ms": round(mh, 2),
            "Footstep": pc.get("Footstep", {}),
            "Gunshot": pc.get("Gunshot", {}),
            "GlassBreak": pc.get("GlassBreak", {}),
        }

    return {"fair_180s": score_slice(ue_180, mod_180), "full_214s": score_slice(ue_records, model_records)}


CLASS_MAP_14 = {"Whoosh": "Throwable", "MetalHit": "Throwable", "Hiss": "Throwable"}
CLASSES_14 = [c for c in CLASSES if c not in CLASS_MAP_14] + ["Throwable"]
C14_TO_IDX = {c: i for i, c in enumerate(CLASSES_14)}


def _scores_14(sc: dict[str, float]) -> list[float]:
    m: dict[str, float] = {}
    for k, v in (sc or {}).items():
        ck = CLASS_MAP_14.get(k, k)
        m[ck] = max(m.get(ck, 0.0), float(v))
    return [m.get(c, 0.0) for c in CLASSES_14]


def load_data71() -> dict:
    d71 = ME / "data71"
    lab = pd.read_csv(d71 / "labels.csv")
    clips, ys, conds, gts_list, non_dry = [], [], [], [], []
    sr_ref = 48000
    for _, g in lab.groupby("scene", sort=True):
        x, sr = sf.read(str(d71 / g["wav"].iloc[0]), dtype="float32", always_2d=True)
        sr_ref = sr
        a = max(0, int((float(g["onset"].min()) - 0.05) * sr))
        piece = x[a:a + sr]
        if len(piece) < sr:
            piece = np.pad(piece, ((0, sr - len(piece)), (0, 0)))
        y = np.zeros(len(CLASSES_14), dtype=np.float32)
        for c in g["cls"]:
            c14 = CLASS_MAP_14.get(c, c)
            y[C14_TO_IDX[c14]] = 1.0
        clips.append(piece)
        ys.append(y)
        conds.append(str(g["condition"].iloc[0]))
        non_dry.append(str(g["acoustics"].iloc[0]) != "dry")
        gts_list.append([{"cls": CLASS_MAP_14.get(r.cls, r.cls), "azimuth": float(r.azimuth), "distance": float(r.distance)} for r in g.itertuples()])
    return {"clips": clips, "sr": sr_ref, "y": np.stack(ys), "conds": np.array(conds), "non_dry": np.array(non_dry), "gts": gts_list}


def eval_data71(d71: dict) -> dict:
    clips, sr, y, conds, gts_list, non_dry = d71["clips"], d71["sr"], d71["y"], d71["conds"], d71["gts"], d71["non_dry"]

    # 1. Heuristic surround_peaks + steer + head_efficientat_mn10_game
    eat = load_adapter("head_efficientat_mn10_game", ME, DEVICE)
    h_preds, h_probs = [], np.zeros((len(clips), len(CLASSES_14)), dtype=np.float32)
    t0 = time.perf_counter()
    for i, c in enumerate(clips):
        peaks = surround_peaks(c, sr)
        if not peaks:
            r = as_list(eat.predict(c.mean(axis=1, keepdims=True), sr))
            h_preds.append([{"class": CLASS_MAP_14.get(x.get("class"), x.get("class")), "azimuth": x.get("azimuth"), "distance": x.get("distance")} for x in r])
            h_probs[i] = _scores_14(r[0].get("scores"))
        else:
            steered = [steer(c, az) for az, _ in peaks]
            res_b = eat.predict_batch(steered, sr)
            row_preds = []
            for (az, _), rb in zip(peaks, res_b):
                v14 = _scores_14(rb[0].get("scores"))
                h_probs[i] = np.maximum(h_probs[i], v14)
                row_preds.append({"class": CLASS_MAP_14.get(rb[0]["class"], rb[0]["class"]), "azimuth": az, "distance": None})
            h_preds.append(row_preds)
    h_ms = (time.perf_counter() - t0) / len(clips) * 1000.0
    del eat
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # 2. Native 7.1 frame_surround71_seld
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    s71 = load_adapter("frame_surround71_seld", ME, DEVICE)
    th_map = getattr(s71, "recommended_thresholds", {})
    th_14_map = {}
    for k, v in th_map.items():
        c14 = CLASS_MAP_14.get(k, k)
        th_14_map[c14] = min(th_14_map.get(c14, float(v)), float(v))
    th_71 = np.array([th_14_map.get(c, 0.4) for c in CLASSES_14], dtype=np.float32)
    s_preds_raw = run_batch(s71, clips, sr)
    s_probs = np.array([_scores_14(r[0].get("scores")) for r in s_preds_raw], dtype=np.float32)
    s_preds = [
        [{"class": CLASS_MAP_14.get(x.get("class"), x.get("class")), "azimuth": x.get("azimuth"), "distance": x.get("distance")} for x in r]
        for r in s_preds_raw
    ]
    # Benchmark k=1 latency & VRAM
    st8 = np.random.default_rng(1).normal(0, 0.2, (sr, 8)).astype(np.float32)
    for _ in range(5):
        s71.predict(st8, sr)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    ts = time.perf_counter()
    for _ in range(40):
        s71.predict(st8, sr)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
        s71_vram = torch.cuda.max_memory_allocated() / 1024 ** 2
    else:
        s71_vram = 0.0
    s71_ms = (time.perf_counter() - ts) / 40 * 1000.0
    del s71
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    def score_360(probs, preds, th):
        res = {
            "single_acc": round(compute_top1(probs[conds == "single"], y[conds == "single"]), 4),
            "bg_acc": round(compute_top1(probs[conds == "bg"], y[conds == "bg"]), 4),
            "multi_acc": round(compute_top1(probs[conds == "multi"], y[conds == "multi"]), 4),
            "overall_acc": round(compute_top1(probs, y), 4),
            "macro_f1": round(compute_macro_f1(probs, y, th), 4),
            "multi_recall": round(compute_multi_recall(probs, y, conds == "multi", th), 4),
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
        res["single_az_mae_360"] = round(float(np.mean(s_errs)), 2) if s_errs else float("nan")
        res["multi_az_mae_360"] = round(float(np.mean(m_errs)), 2) if m_errs else float("nan")
        res["dist_mae"] = round(float(np.mean(d_errs)), 2) if d_errs else float("nan")
        return res

    return {
        "heuristic_surround_peaks_plus_eat": {**score_360(h_probs, h_preds, 0.4), "ms_per_scene": round(h_ms, 2)},
        "frame_surround71_seld": {**score_360(s_probs, s_preds, th_71), "k1_ms": round(s71_ms, 2), "vram_mb": round(s71_vram, 1)},
    }


def eval_jss_multi(splits: dict, wav_map, sr_map, t0, ue_records) -> dict:
    eat = load_adapter("head_efficientat_mn10_game", ME, DEVICE)
    gcc = load_adapter("gcc_phat", ME, "cpu")
    nsep = NeuralSeparator(DEVICE)
    jss = JointSeparatorSED(DEVICE)

    out = {}
    for name, sep, do_sep in (
        ("unseparated_eat", None, False),
        ("stage2_neural_sep_plus_eat", nsep, True),
        ("jss_sep_sed_plus_eat", jss, True),
    ):
        multi_res = {}
        for sname, sdata in splits.items():
            m_idx = np.where(sdata["conds"] == "multi")[0]
            probs = np.zeros((len(m_idx), N_CLASSES), dtype=np.float32)
            for k, si in enumerate(m_idx):
                clip = sdata["stereos"][si]
                sr = sdata["sr"]
                mono = clip.mean(axis=1, keepdims=True)
                orig = eat.predict(mono, sr)[0]["scores"]
                if not do_sep:
                    sc = orig
                elif hasattr(sep, "separate_and_classify"):
                    _, st_sc, mix_sc = sep.separate_and_classify(clip, sr)
                    sc = {c: max(float(orig.get(c, 0.0)), 0.5 * float(mix_sc.get(c, 0.0)), 0.65 * max((s.get(c, 0.0) for s in st_sc), default=0.0)) for c in CLASSES}
                else:
                    stems = sep.separate(clip, sr)
                    st_res = eat.predict_batch(stems[:3], sr) if stems else []
                    sc = {c: max(float(orig.get(c, 0.0)), 0.65 * max((r[0]["scores"].get(c, 0.0) for r in st_res), default=0.0)) for c in CLASSES}
                probs[k] = [float(sc.get(c, 0.0)) for c in CLASSES]
            ym = sdata["y"][m_idx]
            multi_res[sname] = {
                "multi_acc": round(compute_top1(probs, ym), 4),
                "multi_macro_f1": round(compute_macro_f1(probs, ym, 0.4), 4),
                "multi_recall": round(compute_multi_recall(probs, ym, np.ones(len(ym), dtype=bool), 0.4), 4),
            }
        map_res = run_collect_map(eat, gcc, "gcc_phat", wav_map, sr_map, t0, ue_records, streaming=False, hop_s=0.1, separator=sep, spatial_sep=do_sep)
        out[name] = {"test2_multi": multi_res, "collect_map_fair_180s": map_res["fair_180s"]}

    del eat, nsep, jss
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
    gcc = load_adapter("gcc_phat", ME, "cpu")

    report = {"tier1_strong_stereo": {}, "surround71_data71": {}, "streaming_ab": {}, "jss_ab": {}}

    # Part 1: #1 Strongest Stereo Tier
    for sys_name, clf_name, spa_name in (
        ("head_strong_ensemble_plus_gcc", "head_strong_ensemble", "gcc_phat"),
        ("head_strong_hybrid_seld", "head_strong_hybrid_seld", "head_strong_hybrid_seld"),
    ):
        print(f"\n=== Part 1: {sys_name} ===", flush=True)
        clf = load_adapter(clf_name, ME, DEVICE)
        spa = gcc if spa_name == "gcc_phat" else clf
        th_map = getattr(clf, "recommended_thresholds", None)
        th_vec = np.array([float(th_map[c]) for c in CLASSES], dtype=np.float32) if th_map else 0.4

        p_val = results_to_probs(run_batch(clf, val_a, 32000))
        p_zt = results_to_probs(run_batch(clf, zt_a, 32000))
        sres = {
            "val": {"top1": round(compute_top1(p_val, val_data["y"]), 4), "macro_f1": round(compute_macro_f1(p_val, val_data["y"], th_vec), 4), "zt_fpr": round(float((p_zt >= th_vec).any(axis=1).mean()), 4)},
            "test2": {},
            "collect_test": {},
            "collect_map": run_collect_map(clf, spa, spa_name, wav_map, sr_map, t0, ue_records),
            "bench": bench_adapter_pair(clf, spa),
        }
        for sname, sdata in splits.items():
            cls_r = run_batch(clf, sdata["stereos"], sdata["sr"])
            spa_r = None if (spa is clf) else run_batch(spa, sdata["stereos"], sdata["sr"])
            sres["test2"][sname] = score_test2_joint(cls_r, spa_r, sdata, th_vec)
        p1 = results_to_probs(run_batch(clf, col["clips_1s"], col["sr"]))
        p025 = results_to_probs(run_batch(clf, col["clips_025s"], col["sr"]))
        sres["collect_test"] = {"top1_1s": round(compute_top1(p1, col["y"]), 4), "top1_025s": round(compute_top1(p025, col["y"]), 4)}
        report["tier1_strong_stereo"][sys_name] = sres
        print(f"  val={sres['val']} col={sres['collect_test']} bench={sres['bench']}", flush=True)
        print(f"  test2={json.dumps(sres['test2'])}", flush=True)
        print(f"  collect_map={json.dumps(sres['collect_map'])}", flush=True)
        del clf
        gc.collect()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # Part 2: #3 Native 7.1 on data71
    print("\n=== Part 2: Native 7.1 vs Heuristic on data71 (600 scenes / 904 events) ===", flush=True)
    d71 = load_data71()
    report["surround71_data71"] = eval_data71(d71)
    print(json.dumps(report["surround71_data71"], indent=2), flush=True)

    # Part 3: #4A Streaming vs OnsetGate on collect_map
    print("\n=== Part 3: Streaming Mode (#4A) vs OnsetGate on collect_map ===", flush=True)
    hyb = load_adapter("head_hybrid_seld", ME, DEVICE)
    for label, st, hop in (
        ("hybrid_onset_hop0.1", False, 0.1),
        ("hybrid_streaming_hop0.1", True, 0.1),
        ("hybrid_streaming_hop0.05", True, 0.05),
    ):
        report["streaming_ab"][label] = run_collect_map(hyb, hyb, "head_hybrid_seld", wav_map, sr_map, t0, ue_records, streaming=st, hop_s=hop)
        print(f"  {label}: fair_180s={json.dumps(report['streaming_ab'][label]['fair_180s'])}", flush=True)
    del hyb
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # Part 4: #4B JSS vs Stage 2 vs Unseparated
    print("\n=== Part 4: JSS (#4B) vs Stage 2 vs Unseparated ===", flush=True)
    report["jss_ab"] = eval_jss_multi(splits, wav_map, sr_map, t0, ue_records)
    print(json.dumps(report["jss_ab"], indent=2), flush=True)

    out_path = ME / "diagnosis" / "v3_comprehensive_ab.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved comprehensive v3 report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
