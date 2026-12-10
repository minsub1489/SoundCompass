"""What the user sees first: per UE sound, the first event's class (top event of the first hop that has one), how late
it comes, and how often the shown class changes during the first second.

Usage: python first_icon.py <run dir> <tag> [<tag> ...]
Sounds: every UE sound starting at least 3.5 s into the audio. Dog counts as right for UE "Other" (dog barks).
"""
import json
import pickle
import statistics
import sys
from pathlib import Path

run = Path(sys.argv[1])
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
ok = lambda truth, pred: pred == truth or (truth == "Other" and pred == "Dog")

for tag in sys.argv[2:]:
    log = pickle.load(open(run / f"stages_{tag}.pkl", "rb"))
    lo, hi = log[0]["t"] + 3.5, log[-1]["t"] - 1.0
    ss = [s for s in sounds if lo <= s["start"] <= hi]
    first_ok = seen = changes = 0
    lat, gun = [], 0
    for s in ss:
        hops = [h for h in log if s["start"] - 0.05 <= h["t"] <= s["start"] + 1.0 and h["events"]]
        if not hops:
            continue
        seen += 1
        first = hops[0]["events"][0][0]
        first_ok += ok(s["g"]["cls"], first)
        gun += ok(s["g"]["cls"], first) and s["g"]["cls"] == "Gunshot"
        lat.append((hops[0]["t"] - s["start"]) * 1000)
        shown = [h["events"][0][0] for h in hops]
        changes += any(c != shown[0] for c in shown)
    print(f"{tag:42s} shown {seen / len(ss):.2f}, first icon right {first_ok / len(ss):.2f}, gunshot {gun}/10, "
          f"class changes within 1 s {changes / max(seen, 1):.2f}, first icon after {statistics.median(lat):.0f} ms median "
          f"(p90 {sorted(lat)[int(0.9 * (len(lat) - 1))]:.0f})")
