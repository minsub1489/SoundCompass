"""Cut labelled clips from a collect.sh run: one per UE sound, steered to its true direction like the live analyzer.

Usage: python cut_clips.py <split>      (reads collect_<split>/, writes collect_<split>/clips/*.wav + labels.csv)
Each clip is mono 16-bit, 1.5 s from 0.3 s before the UE start, so training can cut 1 s chunks with onset jitter
(train_head.py uses -0.25..+0.35 s). Columns: class (head class), az, dist_m, level (UE), peak_db (clip),
isolated (no other UE sound plays from 0.5 s before to 1.0 s after the start), clean45 (none within 45 degrees
from 0.3 s before to 1.0 s after: steering keeps sounds from other directions out), the UE id and times.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "HaloOverlay" / "analyzer"))
from halo_analyzer.surround import steer  # noqa: E402

split = sys.argv[1]
run = Path(__file__).resolve().parents[1] / f"collect_{split}"
CODE_BACK = {v: k for k, v in json.load(open(run.parent / "collect_families.json"))["code"].items()}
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

out = run / "clips"
out.mkdir(exist_ok=True)
labels = []
for s in segs:
    a = int((s["start"] - 0.3 - meta["t0"]) * sr)
    if a < 0 or a + int(1.5 * sr) > meta["frames"]:
        continue
    audio.seek(a)
    x = audio.read(int(1.5 * sr), dtype="float32", always_2d=True)
    mono = steer(x, s["g"]["az"])[:, 0]
    name = f"{split}_{len(labels):05d}.wav"
    sf.write(out / name, mono, sr, subtype="PCM_16")
    seg = mono[int(0.25 * sr):int(1.3 * sr)]
    labels.append(dict(file=name, cls=CODE_BACK.get(s["g"]["cls"], s["g"]["cls"]), az=s["g"]["az"], dist_m=s["g"]["dist_m"],
                       level=s["g"]["level"], peak_db=float(20 * np.log10(np.abs(seg).max() + 1e-9)),
                       isolated=not any(o is not s and o["start"] <= s["start"] + 1.0 and o["end"] >= s["start"] - 0.5 for o in segs),
                       clean45=not any(o is not s and o["start"] <= s["start"] + 1.0 and o["end"] >= s["start"] - 0.3
                                       and abs((o["g"]["az"] - s["g"]["az"] + 180) % 360 - 180) < 45 for o in segs),
                       ue_id=s["id"], start=s["start"], dur=s["end"] - s["start"]))
df = pd.DataFrame(labels)
df.to_csv(run / "labels.csv", index=False)
print(f"{split}: {len(df)} clips, isolated {df.isolated.sum()}, clean45 {df.clean45.sum()}")
print("clean45 per class", df[df.clean45].groupby("cls").size().to_dict())
