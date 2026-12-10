"""Single-source evaluation of a record.py session (UE ground truth + analyzer).

A truth segment is a run of UE frames in which one id is present; it counts only if no other id plays from 0.5 s before
it starts to 1.0 s after it ends. Model events from the segment start to 1.0 s after its end belong to it.
Usage: python solo_eval.py session.jsonl
"""
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "HaloOverlay" / "tools"))
from compare_streams import _front_back, _wrap  # noqa: E402

rows = [json.loads(l) for l in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if l.strip()]
ue = [(r["recv"], r["msg"]["events"]) for r in rows if r.get("msg", {}).get("src") == "ue"]
model = [(r["recv"], e) for r in rows if r.get("msg", {}).get("src") == "model" for e in r["msg"]["events"]]
t_first, t_last = ue[0][0], ue[-1][0]

# segments: id -> list of [start, end, frames]
segs, open_ = [], {}
for t, evs in ue:
    ids = {e["id"]: e for e in evs}
    for i, e in ids.items():
        if i in open_:
            open_[i]["end"], open_[i]["frames"] = t, open_[i]["frames"] + [(t, e)]
        else:
            open_[i] = {"id": i, "start": t, "end": t, "frames": [(t, e)]}
    for i in list(open_):
        if i not in ids:
            segs.append(open_.pop(i))
segs += open_.values()
segs.sort(key=lambda s: s["start"])


def alone(s):
    return not any(o is not s and o["start"] <= s["end"] + 1.0 and o["end"] >= s["start"] - 0.5 for o in segs)


def truth_at(s, t):
    return min(s["frames"], key=lambda f: abs(f[0] - t))[1]


solo = [s for s in segs if alone(s) and s["end"] < t_last - 1.0]
detected, first_err, all_err, flips, lat, cls_pairs = 0, [], [], [], [], []
by_region = defaultdict(lambda: [0, 0, []])  # region -> [n, detected, errs]
for s in solo:
    ms = [(t, e) for t, e in model if s["start"] <= t <= s["end"] + 1.0]
    g0 = s["frames"][0][1]
    a = abs(g0["az"])
    region = "front (|az|<60)" if a < 60 else ("back (|az|>120)" if a > 120 else "side")
    by_region[region][0] += 1
    if not ms:
        continue
    detected += 1
    by_region[region][1] += 1
    t, e = ms[0]
    g = truth_at(s, t)
    err = abs(_wrap(e["az"] - g["az"]))
    first_err.append(err)
    by_region[region][2].append(err)
    lat.append((t - s["start"]) * 1000)
    cls_pairs.append((g["cls"], e["cls"]))
    for t, e in ms:
        g = truth_at(s, t)
        all_err.append(abs(_wrap(e["az"] - g["az"])))
        f = _front_back(e["az"], g["az"])
        if f is not None:
            flips.append(f)

quiet = [(t, e) for t, e in model if t_first <= t <= t_last and not any(o["start"] - 0.2 <= t <= o["end"] + 1.0 for o in segs)]
dur = t_last - t_first
q = lambda a: f"median {statistics.median(a):5.1f}  mean {statistics.fmean(a):5.1f}  within30 {sum(x <= 30 for x in a) / len(a):.3f}  within15 {sum(x <= 15 for x in a) / len(a):.3f}"
print(f"recording {dur:.0f} s, truth segments {len(segs)}, alone {len(solo)}")
print(f"detected (any model event within segment +1 s): {detected}/{len(solo)} = {detected / len(solo):.3f}")
print(f"first event az error  {q(first_err)}")
print(f"all events az error   {q(all_err)}  (n={len(all_err)})")
print(f"front/back flips      {sum(flips)}/{len(flips)} = {sum(flips) / len(flips):.3f}")
print(f"latency first event   median {statistics.median(lat):.0f} ms, p90 {sorted(lat)[int(0.9 * (len(lat) - 1))]:.0f} ms")
for r, (n, d, errs) in sorted(by_region.items()):
    print(f"  {r:16s} n {n:3d}  detected {d / n:.2f}  " + (f"median err {statistics.median(errs):5.1f}  within30 {sum(x <= 30 for x in errs) / len(errs):.2f}" if errs else ""))
print(f"model events with no truth playing: {len(quiet)} ({len(quiet) / dur * 60:.1f} per minute)")
print("truth classes", Counter(g for g, _ in cls_pairs).most_common())
print("model classes", Counter(m for _, m in cls_pairs).most_common())
