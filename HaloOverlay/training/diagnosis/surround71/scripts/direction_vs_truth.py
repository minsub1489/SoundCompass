"""Direction check independent of onsets: each model event vs the nearest source UE says is playing at that moment.

Usage: python direction_vs_truth.py session.jsonl
Reports azimuth error to the nearest playing source (so it says "points at some real source", not "found every
source"), front/back flips by the evaluate.py rule, and how often a source UE reports had a model event near it.
"""
import bisect
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "HaloOverlay" / "tools"))
from compare_streams import _front_back, _wrap  # noqa: E402

rows = [json.loads(l) for l in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if l.strip()]
ue = [(r["recv"], r["msg"]["events"]) for r in rows if r.get("msg", {}).get("src") == "ue"]
model = [(r["recv"], r["msg"]["events"]) for r in rows if r.get("msg", {}).get("src") == "model" and r["msg"]["events"]]
ue_t = [t for t, _ in ue]
t0, t1 = ue_t[0], ue_t[-1]

errs, flips, quiet_bins = [], [], 0
for t, evs in model:
    if not (t0 <= t <= t1):
        continue
    i = bisect.bisect_right(ue_t, t) - 1
    truth = [e for e in ue[i][1] if e.get("level", 1) > 0]
    if not truth:
        quiet_bins += 1
        continue
    for m in evs:
        g = min(truth, key=lambda e: abs(_wrap(m["az"] - e["az"])))
        errs.append(abs(_wrap(m["az"] - g["az"])))
        f = _front_back(m["az"], g["az"])
        if f is not None:
            flips.append(f)

# Coverage: per UE frame sampled every 0.5 s, share of playing sources with a model event within 30 degrees in the next 1 s.
m_t = [t for t, _ in model]
hit = tot = 0
next_t = t0
for t, evs in ue:
    if t < next_t:
        continue
    next_t = t + 0.5
    j0, j1 = bisect.bisect_left(m_t, t), bisect.bisect_right(m_t, t + 1.0)
    preds = [m["az"] for _, es in model[j0:j1] for m in es]
    for e in evs:
        tot += 1
        hit += any(abs(_wrap(p - e["az"])) <= 30 for p in preds)

n_src = statistics.fmean(len(e) for _, e in ue)
print(f"ue frames {len(ue)}, mean sources playing {n_src:.2f}; model messages with events {len(model)}, events {len(errs)}")
print(f"az error to nearest playing source: median {statistics.median(errs):.1f}, mean {statistics.fmean(errs):.1f}, "
      f"within 30 {sum(e <= 30 for e in errs) / len(errs):.3f}, within 15 {sum(e <= 15 for e in errs) / len(errs):.3f}")
print(f"front/back flips {sum(flips) / len(flips):.3f} of {len(flips)} (lateral +-15 excluded)")
print(f"playing sources with a model event within 30 deg in the next 1 s: {hit / tot:.3f} of {tot}")
