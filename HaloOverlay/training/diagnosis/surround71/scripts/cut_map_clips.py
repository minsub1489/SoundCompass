"""Cut labelled clips from a stereo loopback run (Lvl_HaloTest): one per UE sound, mono mix.

Usage: python cut_map_clips.py      (reads collect_map/, writes collect_map/clips/*.wav + labels.csv)
Same columns as cut_clips.py. Overlay classes are the head classes for Footstep/Door/Gunshot/Explosion/
GlassBreak/Alarm/Vehicle; Throwable and Other are skipped because the head has three or no classes for them.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

name = sys.argv[1] if len(sys.argv) > 1 else "collect_map"
run = Path(__file__).resolve().parents[1] / name
meta = json.load(open(run / "loopback.wav.json", encoding="utf-8"))
audio = sf.SoundFile(str(run / "loopback.wav"))
sr = audio.samplerate
rows = [json.loads(l) for l in (run / "session.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
ue = [(r["recv"], {e["id"]: e for e in r["msg"]["events"]}) for r in rows if r.get("msg", {}).get("src") == "ue"]

segs, cur = [], {}
for t, ids in ue:
    for i, e in ids.items():
        if i in cur:
            cur[i]["end"] = t
        else:
            cur[i] = {"id": i, "start": t, "end": t, "g": e}
    for i in [i for i in cur if i not in ids]:
        segs.append(cur.pop(i))
segs.sort(key=lambda s: s["start"])

KEEP = {"Footstep", "Door", "Gunshot", "Explosion", "GlassBreak", "Alarm", "Vehicle"}
out = run / "clips"
out.mkdir(exist_ok=True)
labels = []
for s in segs:
    if s["g"]["cls"] not in KEEP:
        continue
    a = int((s["start"] - 0.3 - meta["t0"]) * sr)
    if a < 0 or a + int(1.5 * sr) > meta["frames"]:
        continue
    audio.seek(a)
    x = audio.read(int(1.5 * sr), dtype="float32", always_2d=True)
    mono = x.mean(axis=1)
    name = f"map_{len(labels):05d}.wav"
    sf.write(out / name, mono, sr, subtype="PCM_16")
    seg = mono[int(0.25 * sr):int(1.3 * sr)]
    labels.append(dict(file=name, cls=s["g"]["cls"], az=s["g"]["az"], dist_m=s["g"]["dist_m"],
                       level=s["g"]["level"], peak_db=float(20 * np.log10(np.abs(seg).max() + 1e-9)),
                       isolated=not any(o is not s and o["start"] <= s["start"] + 1.0 and o["end"] >= s["start"] - 0.5 for o in segs),
                       clean45=not any(o is not s and o["start"] <= s["start"] + 1.0 and o["end"] >= s["start"] - 0.3
                                       and abs((o["g"]["az"] - s["g"]["az"] + 180) % 360 - 180) < 45 for o in segs),
                       ue_id=s["id"], start=s["start"], dur=s["end"] - s["start"]))
df = pd.DataFrame(labels)
df.to_csv(run / "labels.csv", index=False)
print(f"{name}: {len(df)} clips, isolated {int(df.isolated.sum())}, clean45 {int(df.clean45.sum())}")
print("clean45 per class", df[df.clean45].groupby("cls").size().to_dict())
