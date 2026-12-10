"""For each isolated UE sound, the first analyzer stage that dropped it (from replay_stages.py logs).

Usage: python attribute.py <run dir> [classifier]
"""
import json
import pickle
import statistics
import sys
from collections import Counter
from pathlib import Path

run = Path(sys.argv[1])
clf_name = sys.argv[2] if len(sys.argv) > 2 else "efficientat_mn10"  # the stages_<tag>.pkl tag
log = pickle.load(open(run / f"stages_{clf_name}.pkl", "rb"))
rows = [json.loads(l) for l in (run / "session.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
ue = [(r["recv"], r["msg"]["events"]) for r in rows if r.get("msg", {}).get("src") == "ue"]
t_lo, t_hi = log[0]["t"], log[-1]["t"]

segs, open_ = [], {}
for t, evs in ue:
    ids = {e["id"]: e for e in evs}
    for i, e in ids.items():
        if i in open_:
            open_[i]["end"] = t
        else:
            open_[i] = {"id": i, "start": t, "end": t, "g": e}
    for i in list(open_):
        if i not in ids:
            segs.append(open_.pop(i))
segs.sort(key=lambda s: s["start"])
solo = [s for s in segs if t_lo + 3.5 <= s["start"] and s["end"] + 1.0 <= t_hi
        and not any(o is not s and o["start"] <= s["end"] + 1.0 and o["end"] >= s["start"] - 0.5 for o in segs)]

verdicts, lags = Counter(), []
print(f"{'cls':10s} {'dur':>4s} {'dist':>5s} {'rise':>5s} {'lag':>5s} {'best overlay score':24s} raw top-1 -> verdict")
for s in solo:
    hops = [h for h in log if s["start"] - 0.1 <= h["t"] <= s["end"] + 1.0]
    rise = max((h.get("rise", -99) for h in hops), default=-99)
    onset_h = [h for h in hops if h.get("onset")]
    lag = (onset_h[0]["t"] - s["start"]) if onset_h else float("nan")
    if onset_h:
        lags.append(lag)
    scored = [h for h in hops if "overlay_best" in h and h.get("allow_new")]
    best = max((h["overlay_best"] for h in scored if h["overlay_best"]), key=lambda kv: kv[1], default=None)
    raw = max((h["raw_top"][0] for h in scored if h.get("raw_top")), key=lambda kv: kv[1], default=None)
    if any(h["events"] for h in hops):
        v = "detected"
    elif not onset_h:
        v = "no onset"
    elif not any(h.get("passes") for h in scored):
        v = "score below threshold"
    else:
        v = "no direction"
    verdicts[v] += 1
    bs = f"{best[0]} {best[1]:.3f}" if best else "-"
    rs = f"{raw[0][:22]} {raw[1]:.2f}" if raw else "-"
    print(f"{s['g']['cls']:10s} {s['end'] - s['start']:4.1f} {s['g']['dist_m']:5.1f} {rise:5.1f} {lag:5.2f} {bs:24s} {rs} -> {v}")
print(verdicts.most_common())
if lags:
    print(f"onset lag after UE start: median {statistics.median(lags):.2f} s")
