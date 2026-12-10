"""Score replay logs (replay_stages.py) of the single-source run: detection, class, direction, false events.

Usage: python score_run.py <run dir> <tag> [<tag> ...]
A UE sound counts as detected when an event appears from its start to 0.6 s after (the onset grace plus one hop).
Its class is the first event's class; UE files the dog barks under "Other", so Dog counts as right for Other.
False events: hops with events when no UE sound played from 0.2 s before to 1.5 s after (the 1 s window tail).
"""
import json
import pickle
import statistics
import sys
from pathlib import Path

run, tags = Path(sys.argv[1]), sys.argv[2:]
rows = [json.loads(l) for l in (run / "session.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
ue = [(r["recv"], {e["id"]: e for e in r["msg"]["events"]}) for r in rows if r.get("msg", {}).get("src") == "ue"]
sounds, cur = [], {}
for t, ids in ue:
    for i, e in ids.items():
        if i in cur:
            cur[i]["end"] = t
        else:
            cur[i] = {"start": t, "end": t, "g": e}
    for i in [i for i in cur if i not in ids]:
        sounds.append(cur.pop(i))
sounds += cur.values()
ok = lambda truth, pred: pred == truth or (truth == "Other" and pred == "Dog")
wrap = lambda a: (a + 180.0) % 360.0 - 180.0

for tag in tags:
    log = pickle.load(open(run / f"stages_{tag}.pkl", "rb"))
    lo, hi = log[0]["t"] + 3.5, log[-1]["t"] - 1.0
    ss = [s for s in sounds if lo <= s["start"] <= hi]
    hit = right = 0
    errs, per = [], {}
    for s in ss:
        ev = next((h["events"] for h in log if s["start"] <= h["t"] <= s["start"] + 0.6 and h["events"]), None)
        c = s["g"]["cls"]
        n, d, r = per.get(c, (0, 0, 0))
        if ev:
            hit += 1
            good = any(ok(c, cls) for cls, _ in ev)
            right += good
            errs.append(min(abs(wrap(az - s["g"]["az"])) for _, az in ev))
            per[c] = (n + 1, d + 1, r + good)
        else:
            per[c] = (n + 1, d, r)
    false = [h for h in log if h["events"] and lo <= h["t"] <= hi and not any(s["start"] - 0.2 <= h["t"] <= s["end"] + 1.5 for s in sounds)]
    minutes = (hi - lo) / 60
    print(f"{tag}: sounds {len(ss)}, detected {hit / len(ss):.2f}, class right {right / len(ss):.2f} (of detected {right / max(hit, 1):.2f}), "
          f"az median {statistics.median(errs):.1f}, false hops {len(false)} ({len(false) / minutes:.1f}/min)")
    print("   per class (n, detected, right):", {c: v for c, v in sorted(per.items())})
