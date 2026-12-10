"""Run one model adapter over the synthetic scenes and score class, azimuth and distance.

  .venv/Scripts/python evaluate.py gcc_phat [--data data] [--chunk 1.0] [--limit N]
  .venv/Scripts/python evaluate.py --rescore results_v2/data_test2_binaural/*_cuda   (re-score saved per_event.csv)

An adapter is adapters/<name>.py with a class `Adapter` that has
    predict(audio: np.ndarray (samples, channels) float32, sr: int) -> {"class": str|None,
                                                                         "azimuth": deg|None, "distance": m|None}
(it may return a list of such dicts for polyphonic output). Azimuth: 0 = front, +90 = right, +-180 = behind.
None means "this model does not estimate that"; those metrics become NaN instead of zero.

Each scene is cut to one chunk of --chunk seconds starting 50 ms before the first onset; that chunk is what
predict() gets and what ms/chunk measures. Predictions are matched to ground-truth events greedily
(same class first, then smallest azimuth error); unmatched ground-truth events count as misses.
Writes results/<adapter>_<device>/per_event.csv, summary.csv, summary.md and speed.json (overall + split by every difficulty axis).
"""
import argparse
import importlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

HERE = Path(__file__).resolve().parent
DIST_EDGES = (5.0, 15.0)  # near <5 m, mid 5-15 m, far >=15 m
AXES = ["condition", "acoustics", "snr_db", "bg_type", "n_events", "dist_bin", "cls", "az_region"]


def wrap180(a):
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


def ang_err(a, b):
    return np.abs(wrap180(np.asarray(a, float) - np.asarray(b, float)))


def fold_front(a):
    """Mirror rear azimuths onto the front hemisphere (what ITD/ILD can resolve): 150 -> 30, -120 -> -60."""
    a = wrap180(a)
    return np.where(np.abs(a) > 90, np.sign(a) * 180 - a, a)


def front_back_confused(pred, gt, lateral_margin=15.0):
    """True when the prediction is nearer the front/back mirror of the truth than the truth itself.
    Sources within lateral_margin of +-90 are excluded (their mirror is almost the same direction)."""
    pred, gt = np.asarray(pred, float), np.asarray(gt, float)
    near_lateral = np.abs(np.abs(wrap180(gt)) - 90) < lateral_margin
    confused = ang_err(pred, 180 - gt) < ang_err(pred, gt)
    return np.where(near_lateral, np.nan, confused.astype(float))


def dist_bin(d):
    if d is None or (isinstance(d, float) and math.isnan(d)):
        return None
    return "near" if d < DIST_EDGES[0] else "mid" if d < DIST_EDGES[1] else "far"


def az_region(a):
    a = abs(float(wrap180(a)))
    return "front" if a <= 45 else "side" if a <= 135 else "back"


def as_list(pred):
    preds = pred if isinstance(pred, list) else [pred]
    out = []
    for p in preds:
        out.append({"class": p.get("class"), "azimuth": p.get("azimuth"), "distance": p.get("distance")})
    return out


def match(preds, gts):
    """Greedy matching. gts: list of dict(cls, azimuth) in event order (event 0 = the one the chunk is cut at).
    A prediction with a class takes the same-class event nearest in azimuth (else the nearest event). A prediction
    without a class takes the next unmatched event in order: picking the nearest event would let a class-less
    model choose among 2-3 true directions and look better than it is.
    Returns list (len gts) of pred index or None."""
    assign = [None] * len(gts)
    for pi, p in enumerate(preds):
        if p["class"] is None:
            free = [gi for gi in range(len(gts)) if assign[gi] is None]
            if free:
                assign[free[0]] = pi
            continue
        best, best_cost = None, None
        for gi, g in enumerate(gts):
            if assign[gi] is not None:
                continue
            cost = (0 if p["class"] == g["cls"] else 1000) + (float(ang_err(p["azimuth"], g["azimuth"])) if p["azimuth"] is not None else 0)
            if best_cost is None or cost < best_cost:
                best, best_cost = gi, cost
        if best is not None:
            assign[best] = pi
    return assign


def macro_f1(gt, pred):
    labels = sorted(set(gt) | {p for p in pred if p != "none"})
    f1 = []
    for c in labels:
        tp = sum(1 for g, p in zip(gt, pred) if g == c and p == c)
        fp = sum(1 for g, p in zip(gt, pred) if g != c and p == c)
        fn = sum(1 for g, p in zip(gt, pred) if g == c and p != c)
        f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f1)) if f1 else float("nan")


def front_back_balanced(df):
    """Mean of front-truth and rear-truth hemisphere accuracy: 0.5 for a model that always answers one hemisphere
    (front_back_rate then just equals the share of rear truths), 1.0 when it resolves front from back."""
    fb = df["front_back"]
    rear = np.abs(wrap180(df["azimuth"])) > 90
    parts = [fb[sel].dropna() for sel in (rear, ~rear)]
    return float(1 - np.mean([p.mean() for p in parts])) if all(len(p) for p in parts) else float("nan")


def score_rows(df, has_class, has_az, has_dist):
    m = {"n_events": len(df)}
    m["event_recall"] = float(df["matched"].mean())
    # share of predictions that matched an event; only meaningful when the group holds whole scenes
    whole = df.groupby("scene").size().eq(df.drop_duplicates("scene").set_index("scene")["n_events"]).all()
    n_pred = df.drop_duplicates("scene")["n_preds"].sum()
    m["pred_precision"] = float(df["matched"].sum() / n_pred) if whole and n_pred else float("nan")
    # best recall reachable with this many predictions per scene (a one-output model caps at 1/n_events)
    sc = df.drop_duplicates("scene")
    m["recall_cap"] = float(np.minimum(sc["n_preds"], sc["n_events"]).sum() / sc["n_events"].sum()) if whole else float("nan")
    if has_class:
        m["class_acc"] = float((df["pred_class"] == df["cls"]).mean())
        hit = df[df["matched"].astype(bool)]
        m["class_acc_matched"] = float((hit["pred_class"] == hit["cls"]).mean()) if len(hit) else float("nan")
        m["class_macro_f1"] = macro_f1(list(df["cls"]), list(df["pred_class"].fillna("none")))
    else:
        m["class_acc"] = m["class_acc_matched"] = m["class_macro_f1"] = float("nan")
    e = df["az_err"].dropna()
    if has_az and len(e):
        m.update(az_mae=float(e.mean()), az_median=float(e.median()), az_within15=float((e <= 15).mean()),
                 az_within30=float((e <= 30).mean()), az_folded_mae=float(df["az_err_folded"].dropna().mean()),
                 front_back_rate=float(df["front_back"].dropna().mean()) if df["front_back"].notna().any() else float("nan"),
                 front_back_bal_acc=front_back_balanced(df))
    else:
        m.update({k: float("nan") for k in ("az_mae", "az_median", "az_within15", "az_within30", "az_folded_mae", "front_back_rate",
                                            "front_back_bal_acc")})
    # "dry" scenes have no distance cue by construction, so they are left out of the distance metrics
    d = df[df["acoustics"] != "dry"].dropna(subset=["pred_distance"])
    if has_dist and len(d):
        m["dist_bin_acc"] = float((d["pred_dist_bin"] == d["dist_bin"]).mean())
        m["dist_mae_m"] = float((d["pred_distance"] - d["distance"]).abs().mean())
        m["dist_spearman"] = float(d["pred_distance"].corr(d["distance"], method="spearman")) if len(d) > 2 else float("nan")
    else:
        m["dist_bin_acc"] = m["dist_mae_m"] = m["dist_spearman"] = float("nan")
    return m


def load_adapter(name, device):
    sys.path.insert(0, str(HERE))
    return importlib.import_module(f"adapters.{name}").Adapter(device=device)


def gpu_peak_mb(device, reset=False):
    torch = sys.modules.get("torch")
    if device != "cuda" or torch is None or not torch.cuda.is_available():
        return None
    if reset:
        torch.cuda.reset_peak_memory_stats()
        return None
    return torch.cuda.max_memory_allocated() / 2**20


def sync():
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()


def run(adapter, data_dir, chunk_s, limit=None, device="cpu"):
    labels = pd.read_csv(data_dir / "labels.csv")
    scenes = list(labels.groupby("scene", sort=True))[:limit]
    rows, times = [], []
    first = True
    for scene_id, g in scenes:
        x, sr = sf.read(str(data_dir / g["wav"].iloc[0]), dtype="float32", always_2d=True)
        a = max(0, int((g["onset"].min() - 0.05) * sr))
        chunk = x[a:a + int(chunk_s * sr)]
        if first:  # warm-up (model load, CUDA kernels) is not timed
            for _ in range(3):
                adapter.predict(chunk, sr)
            gpu_peak_mb(device, reset=True)
            first = False
        sync()
        t = time.perf_counter()
        preds = as_list(adapter.predict(chunk, sr))
        sync()
        times.append((time.perf_counter() - t) * 1000)
        gts = g.to_dict("records")
        for gt, pi in zip(gts, match(preds, gts)):
            p = preds[pi] if pi is not None else {"class": None, "azimuth": None, "distance": None}
            r = dict(gt, matched=pi is not None, pred_class=p["class"], pred_azimuth=p["azimuth"], pred_distance=p["distance"])
            if p["azimuth"] is not None:
                r["az_err"] = float(ang_err(p["azimuth"], gt["azimuth"]))
                r["az_err_folded"] = float(ang_err(fold_front(p["azimuth"]), fold_front(gt["azimuth"])))
                r["front_back"] = float(front_back_confused(p["azimuth"], gt["azimuth"]))
            r["pred_dist_bin"] = dist_bin(p["distance"])
            r["ms_per_chunk"] = times[-1]
            r["n_preds"] = len(preds)
            rows.append(r)
    df = pd.DataFrame(rows)
    for c in ("az_err", "az_err_folded", "front_back", "pred_distance", "pred_class", "pred_dist_bin"):
        if c not in df:
            df[c] = np.nan
    df["az_region"] = [az_region(a) for a in df["azimuth"]]
    # adapters on another framework (TensorFlow) report their own peak
    vram = adapter.vram_peak_mb() if hasattr(adapter, "vram_peak_mb") else gpu_peak_mb(device)
    return df, np.array(times), vram


def summarize(df, times, vram):
    has = dict(has_class=df["pred_class"].notna().any(), has_az=df["az_err"].notna().any(),
               has_dist=df["pred_distance"].notna().any())
    out = [dict(axis="overall", value="all", **score_rows(df, **has))]
    for ax in AXES:
        for v, g in df.groupby(ax, sort=True):
            out.append(dict(axis=ax, value=str(v), **score_rows(g, **has)))
    s = pd.DataFrame(out)
    speed = dict(ms_per_chunk_mean=float(times.mean()), ms_per_chunk_p95=float(np.percentile(times, 95)),
                 vram_peak_mb=vram if vram is not None else float("nan"), chunks=len(times))
    return s, speed


def write_report(name, s, speed, chunk_s, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    s.to_csv(out_dir / "summary.csv", index=False)
    cols = ["value", "n_events", "event_recall", "recall_cap", "pred_precision", "class_acc", "class_acc_matched", "class_macro_f1",
            "az_mae", "az_median", "az_within15", "az_within30", "az_folded_mae", "front_back_rate", "front_back_bal_acc",
            "dist_bin_acc", "dist_mae_m", "dist_spearman"]
    vram = "n/a (no CUDA model)" if math.isnan(speed["vram_peak_mb"]) else f"{speed['vram_peak_mb']:.0f} MB"
    md = [f"# {name}", "",
          f"chunk {chunk_s:.2f} s, {speed['chunks']} chunks: {speed['ms_per_chunk_mean']:.2f} ms/chunk mean, "
          f"{speed['ms_per_chunk_p95']:.2f} ms p95, VRAM peak {vram}", "",
          "Angles in degrees, distance in metres. NaN = the adapter does not output that quantity."]
    for ax in ["overall"] + AXES:
        md += ["", f"## {ax}", "", s[s["axis"] == ax][cols].to_markdown(index=False, floatfmt=".3f")]
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("adapter", nargs="?", help="module name in adapters/, e.g. gcc_phat")
    ap.add_argument("--rescore", nargs="+", metavar="DIR", help="rewrite summary.* from existing per_event.csv (after a metric "
                                                                "change); no model is run")
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--chunk", type=float, default=1.0, help="seconds of audio per predict() call")
    ap.add_argument("--limit", type=int, default=None, help="only the first N scenes")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="passed to Adapter(device=...)")
    ap.add_argument("--out", default=None, help="default results/<adapter>_<device>")
    a = ap.parse_args(argv)
    if a.rescore:
        for d in map(Path, a.rescore):
            speed = json.loads((d / "speed.json").read_text())
            s, _ = summarize(pd.read_csv(d / "per_event.csv"), np.zeros(1), None)
            write_report(speed["name"], s, speed, speed["chunk_s"], d)
        print(f"rescored {len(a.rescore)} result folders")
        return
    if not a.adapter:
        ap.error("adapter is required unless --rescore is given")
    adapter = load_adapter(a.adapter, a.device)
    name = getattr(adapter, "name", a.adapter)
    df, times, vram = run(adapter, Path(a.data), a.chunk, a.limit, a.device)
    out_dir = Path(a.out) if a.out else HERE / "results" / f"{a.adapter}_{a.device}" 
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "per_event.csv", index=False)
    s, speed = summarize(df, times, vram)
    write_report(name, s, speed, a.chunk, out_dir)
    (out_dir / "speed.json").write_text(json.dumps(dict(speed, adapter=a.adapter, name=name, device=a.device,
                                                        chunk_s=a.chunk), indent=1))
    print((out_dir / "summary.md").read_text(encoding="utf-8").split("## condition")[0])
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
