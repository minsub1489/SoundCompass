"""Compare Unreal ground truth with the analyzer's events from one record.py session.

Usage: py -3.12 compare_streams.py session.jsonl [--window 1.0] [--max-az-err 30]
Each ground-truth onset (first message with a new ue id) is paired with the first unused model onset that arrives
0..window s later within max-az-err degrees (for a folded stereo azimuth, fb < 0.5, its front/back mirror counts too).
Latency counts only pairs whose class also matches.
"""
import argparse
import json
import math
import statistics
from pathlib import Path


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _front_back(pred, truth, lateral_margin=15.0):
    """Same rule as Saved/ModelEval/evaluate.py: closer to the front/back mirror than to the truth."""
    if abs(abs(_wrap(truth)) - 90.0) <= lateral_margin:
        return None
    mirror = _wrap(180.0 - truth)
    return abs(_wrap(pred - mirror)) < abs(_wrap(pred - truth))


def _onsets(records, src):
    """Track first appearance and (for 2-stage Unknown -> class promotion) first classified appearance per id."""
    seen: dict[int, dict] = {}
    out = []
    for r in records:
        m = r.get("msg")
        if not m or m.get("src") != src:
            continue
        for e in m.get("events", []):
            eid = e["id"]
            if eid not in seen:
                row = {
                    "recv": r["recv"],
                    "cls": e["cls"],
                    "az": float(e["az"]),
                    "fb": float(e.get("fb", 1.0)),
                    "dist_bin": e.get("dist_bin"),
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
                if row["dist_bin"] is None and e.get("dist_bin") is not None:
                    row["dist_bin"] = e.get("dist_bin")
    return out


def compare(records: list[dict], window_s: float = 1.0, max_az_err: float = 30.0, truth_src: str = "ue") -> dict:
    truth, model = _onsets(records, truth_src), _onsets(records, "model")
    used, pairs = set(), []
    for g in truth:
        for i, m in enumerate(model):
            # A folded (front/back unknown) azimuth also matches through its mirror; _front_back then counts it.
            near = min(abs(_wrap(m["az"] - g["az"])), abs(_wrap(180.0 - m["az"] - g["az"])) if m["fb"] < 0.5 else 360.0)
            if i not in used and 0.0 <= m["recv"] - g["recv"] <= window_s and near <= max_az_err:
                used.add(i)
                pairs.append((g, m))
                break
    nan = float("nan")
    latencies = [(m["classified_recv"] - g["recv"]) * 1000.0
                 for g, m in pairs if m["final_cls"] == g["cls"] and m["classified_recv"] is not None]
    dir_latencies = [(m["recv"] - g["recv"]) * 1000.0 for g, m in pairs]
    flips = [f for f in (_front_back(m["az"], g["az"]) for g, m in pairs) if f is not None]
    dist_pairs = [(g["dist_bin"], m["dist_bin"]) for g, m in pairs
                  if g["dist_bin"] is not None and m["dist_bin"] is not None]
    per_class: dict[str, dict] = {}
    for g in truth:
        per_class.setdefault(g["cls"], {"truth": 0, "matched": 0, "correct": 0})["truth"] += 1
    for g, m in pairs:
        entry = per_class[g["cls"]]
        entry["matched"] += 1
        if m["final_cls"] == g["cls"]:
            entry["correct"] += 1
    return {
        "n_truth": len(truth), "n_model": len(model), "n_matched": len(pairs),
        "recall": len(pairs) / len(truth) if truth else nan,
        "precision": len(pairs) / len(model) if model else nan,
        "class_acc": sum(m["final_cls"] == g["cls"] for g, m in pairs) / len(pairs) if pairs else nan,
        "dist_bin_acc": sum(a == b for a, b in dist_pairs) / len(dist_pairs) if dist_pairs else nan,
        "n_dist_pairs": len(dist_pairs),
        "az_mae": statistics.fmean(abs(_wrap(m["az"] - g["az"])) for g, m in pairs) if pairs else nan,
        "front_back_rate": sum(flips) / len(flips) if flips else nan,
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
    records = [json.loads(line) for line in args.path.read_text(encoding="utf-8").splitlines() if line.strip()]
    result = compare(records, args.window, args.max_az_err, truth_src=args.truth_src)
    scalar_items = [(k, v) for k, v in result.items() if k != "per_class"]
    width = max(len(k) for k, _ in scalar_items)
    for key, value in scalar_items:
        print(f"{key:<{width}}  {value:.3f}" if isinstance(value, float) else f"{key:<{width}}  {value}")
    if args.per_class and result["per_class"]:
        print("\nPer-class breakdown:")
        for cls, stats in sorted(result["per_class"].items()):
            rec = stats["matched"] / stats["truth"] if stats["truth"] else 0.0
            acc = stats["correct"] / stats["matched"] if stats["matched"] else 0.0
            print(f"  {cls:<12} truth={stats['truth']:3d} matched={stats['matched']:3d} recall={rec:.2f} acc={acc:.2f}")


if __name__ == "__main__":
    main()
