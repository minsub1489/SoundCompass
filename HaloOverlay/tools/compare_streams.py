"""Compare Unreal ground truth with the analyzer's events from one record.py session.

Usage: py -3.12 compare_streams.py session.jsonl [--window 1.0] [--max-az-err 30]
Each ground-truth onset (first message with a new ue id) is paired with the first unused model onset that arrives
0..window s later within max-az-err degrees (for a folded stereo azimuth, fb < 0.5, its front/back mirror counts too).
Pass 1 pairs exact class matches first; Pass 2 pairs remaining truth events by azimuth.
Latency counts only pairs whose class also matches.
"""
import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _front_back(pred, truth, lateral_margin=15.0):
    """Same rule as HaloOverlay/training/evaluate.py: closer to the front/back mirror than to the truth."""
    if abs(abs(_wrap(truth)) - 90.0) <= lateral_margin:
        return None
    mirror = _wrap(180.0 - truth)
    return abs(_wrap(pred - mirror)) < abs(_wrap(pred - truth))


def _dist_bin_of(event: dict) -> str | None:
    db = event.get("dist_bin")
    if db in ("near", "mid", "far"):
        return db
    dm = event.get("dist_m")
    if dm is None:
        return None
    dm = float(dm)
    return "near" if dm < 5.0 else ("mid" if dm < 15.0 else "far")


def _onsets(records, src):
    """Track first appearance and (for 2-stage Unknown -> class promotion) first classified appearance per id."""
    seen: dict[int, dict] = {}
    out = []
    for r in records:
        m = r.get("msg")
        if not m or m.get("src") != src:
            continue
        for e in m.get("events", []):
            if e.get("pending"):
                continue
            eid = e["id"]
            if eid not in seen:
                row = {
                    "recv": r["recv"],
                    "cls": e["cls"],
                    "az": float(e["az"]),
                    "fb": float(e.get("fb", 1.0)),
                    "dist_bin": _dist_bin_of(e),
                    "classified_recv": r["recv"] if e["cls"] != "Unknown" else None,
                    "final_cls": e["cls"],
                }
                seen[eid] = row
                out.append(row)
            else:
                row = seen[eid]
                # Track promotion from neutral Unknown -> classified label
                if row["final_cls"] == "Unknown" and e["cls"] != "Unknown":
                    row["final_cls"] = e["cls"]
                    row["classified_recv"] = r["recv"]
                if row["dist_bin"] is None:
                    db = _dist_bin_of(e)
                    if db is not None:
                        row["dist_bin"] = db
    return out


def _matches(g: dict, m: dict, window_s: float, max_az_err: float) -> bool:
    near = min(abs(_wrap(m["az"] - g["az"])), abs(_wrap(180.0 - m["az"] - g["az"])) if m["fb"] < 0.5 else 360.0)
    return 0.0 <= m["recv"] - g["recv"] <= window_s and near <= max_az_err


def compare(records: list[dict], window_s: float = 1.0, max_az_err: float = 30.0, truth_src: str = "ue") -> dict:
    truth, model = _onsets(records, truth_src), _onsets(records, "model")
    used_t, used_m, pairs = set(), set(), []
    # Pass 1: exact class matches (supports Unknown -> classified promotion via final_cls)
    for ti, g in enumerate(truth):
        for mi, m in enumerate(model):
            if mi not in used_m and m["final_cls"] == g["cls"] and _matches(g, m, window_s, max_az_err):
                used_t.add(ti)
                used_m.add(mi)
                pairs.append((g, m))
                break
    # Pass 2: remaining truth events by azimuth only
    for ti, g in enumerate(truth):
        if ti in used_t:
            continue
        for mi, m in enumerate(model):
            if mi not in used_m and _matches(g, m, window_s, max_az_err):
                used_t.add(ti)
                used_m.add(mi)
                pairs.append((g, m))
                break

    nan = float("nan")
    latencies = [(m["classified_recv"] - g["recv"]) * 1000.0
                 for g, m in pairs if m["final_cls"] == g["cls"] and m["classified_recv"] is not None]
    dir_latencies = [(m["recv"] - g["recv"]) * 1000.0 for g, m in pairs]
    flips = [f for f in (_front_back(m["az"], g["az"]) for g, m in pairs) if f is not None]
    dist_pairs = [(g["dist_bin"], m["dist_bin"]) for g, m in pairs
                  if g["dist_bin"] is not None and m["dist_bin"] is not None]

    recall = len(pairs) / len(truth) if truth else nan
    precision = len(pairs) / len(model) if model else nan
    if math.isnan(recall) or math.isnan(precision):
        f1 = nan
    elif recall + precision == 0.0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)

    cls_truth: dict[str, int] = defaultdict(int)
    cls_pred: dict[str, int] = defaultdict(int)
    cls_matched: dict[str, int] = defaultdict(int)
    cls_correct: dict[str, int] = defaultdict(int)
    for g in truth:
        cls_truth[g["cls"]] += 1
    for m in model:
        cls_pred[m["final_cls"]] += 1
    for g, m in pairs:
        cls_matched[g["cls"]] += 1
        if m["final_cls"] == g["cls"]:
            cls_correct[g["cls"]] += 1
    per_class = {}
    for c in sorted(set(cls_truth) | set(cls_pred)):
        nt = cls_truth[c]
        np_ = cls_pred[c]
        nc = cls_correct[c]
        nm = cls_matched[c]
        r_c = nc / nt if nt else nan
        p_c = nc / np_ if np_ else nan
        f1_c = (0.0 if (r_c + p_c == 0.0) else 2.0 * p_c * r_c / (p_c + r_c)) if (not math.isnan(r_c) and not math.isnan(p_c)) else nan
        per_class[c] = {
            "n_truth": nt, "n_pred": np_, "n_matched": nm, "n_correct": nc,
            "truth": nt, "matched": nm, "correct": nc,
            "recall": r_c, "precision": p_c, "f1": f1_c,
        }

    return {
        "n_truth": len(truth), "n_model": len(model), "n_matched": len(pairs),
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "fragmentation": len(model) / len(truth) if truth else nan,
        "class_acc": sum(m["final_cls"] == g["cls"] for g, m in pairs) / len(pairs) if pairs else nan,
        "az_mae": statistics.fmean(abs(_wrap(m["az"] - g["az"])) for g, m in pairs) if pairs else nan,
        "front_back_rate": sum(flips) / len(flips) if flips else nan,
        "dist_bin_acc": sum(gb == mb for gb, mb in dist_pairs) / len(dist_pairs) if dist_pairs else nan,
        "n_dist_pairs": len(dist_pairs),
        "direction_latency_ms_median": statistics.median(dir_latencies) if dir_latencies else nan,
        "latency_ms_median": statistics.median(latencies) if latencies else nan,
        "latency_ms_p90": sorted(latencies)[min(len(latencies) - 1, math.ceil(0.9 * len(latencies)) - 1)] if latencies else nan,
        "per_class": per_class,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", type=Path)
    ap.add_argument("--window", type=float, default=1.0)
    ap.add_argument("--max-az-err", type=float, default=30.0)
    ap.add_argument("--truth-src", default="ue", help="ground truth src field (ue or webtestbed)")
    ap.add_argument("--per-class", action="store_true", help="print per-class recall and accuracy breakdown")
    args = ap.parse_args()
    with args.path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    result = compare(records, args.window, args.max_az_err, truth_src=args.truth_src)
    scalars = {k: v for k, v in result.items() if k != "per_class"}
    width = max(map(len, scalars))
    for key, value in scalars.items():
        print(f"{key:<{width}}  {value:.3f}" if isinstance(value, float) else f"{key:<{width}}  {value}")
    if result["per_class"] and (args.per_class or any(row["n_truth"] for row in result["per_class"].values())):
        print("\nper_class:")
        for cls, row in result["per_class"].items():
            print(f"  {cls:<12} truth={row['n_truth']} pred={row['n_pred']} correct={row['n_correct']} "
                  f"R={row['recall']:.3f} P={row['precision']:.3f} F1={row['f1']:.3f}")


if __name__ == "__main__":
    main()
