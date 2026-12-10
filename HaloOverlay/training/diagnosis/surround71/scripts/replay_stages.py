"""Replay a loopback WAV through the analyzer offline and log every stage per 0.1 s hop, then attribute each isolated
UE sound to the first stage that dropped it.

Usage: python replay_stages.py <run dir with loopback.wav(.json) and session.jsonl> [classifier]
Stages per hop: onset rise (max band rise over the 3 s median, dB), whether new classes are allowed, raw classifier
top labels, best overlay score and whether it passes the threshold, surround peaks, final events.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

AN = Path(__file__).resolve().parents[5] / "HaloOverlay" / "analyzer"
sys.path.insert(0, str(AN))
from halo_analyzer import pipeline as P  # noqa: E402
from halo_analyzer.adapters import class_scores, load_adapter, overlay_scores  # noqa: E402
from halo_analyzer.audio import Windower  # noqa: E402
from halo_analyzer.gate import band_db  # noqa: E402

run = Path(sys.argv[1])
clf_name = sys.argv[2] if len(sys.argv) > 2 else "efficientat_mn10"
override = sys.argv[3] if len(sys.argv) > 3 else None  # a threshold, or a JSON object of AnalyzerConfig fields
meta = json.load(open(run / "loopback.wav.json", encoding="utf-8"))
audio, sr = sf.read(str(run / "loopback.wav"), dtype="float32", always_2d=True)
cfg = P.AnalyzerConfig(**json.load(open(AN / "analyzer.json", encoding="utf-8")))
if override and override.startswith("{"):
    for k, v in json.loads(override).items():
        setattr(cfg, k, v)
elif override:
    cfg.default_threshold = float(override)
clf = load_adapter(clf_name, AN.parents[1] / "HaloOverlay" / "training", "cuda")
an = P.Analyzer(clf, None, None, cfg)

log, cur = [], {}
orig_predict, orig_peaks, orig_update = clf.predict, P.surround_peaks, an.onset.update


def predict(x, s):
    r = orig_predict(x, s)
    raw = class_scores(r)
    cur["raw_top"] = sorted(raw.items(), key=lambda kv: -kv[1])[:3]
    ov = overlay_scores(raw, cfg.class_map)
    cur["overlay_best"] = max(ov.items(), key=lambda kv: kv[1]) if ov else None
    cur["passes"] = [c for c, v in ov.items() if an.classes.passes(c, v)]
    return r


def peaks(w, s, *a, **k):
    p = orig_peaks(w, s, *a, **k)
    cur["peaks"] = p
    return p


def update(w, s):
    hop = w[-int(round(an.onset.hop_s * s)):]
    if an.onset.history:
        cur["rise"] = float(np.max(band_db(hop, s, an.onset.n_bands) - np.median(an.onset.history, axis=0)))
    r = orig_update(w, s)
    cur["onset"] = r
    return r


clf.predict, P.surround_peaks, an.onset.update = predict, peaks, update
win = Windower()
block = sr // 100
k = 0
for i in range(0, len(audio), block):
    for w in win.push(audio[i:i + block], sr):
        t = meta["t0"] + (sr * win.window_s + k * round(win.hop_s * sr)) / sr  # perf_counter at the window's end
        k += 1
        cur = {"t": t}
        mode, events = an.process(w, sr, t)
        cur["allow_new"] = t <= an.new_until
        cur["events"] = [(e.cls, round(e.az, 1)) for e in events]
        log.append(cur)
tag = clf_name + ("" if not override else ("_" + "_".join(f"{k}{v}" for k, v in json.loads(override).items()) if override.startswith("{") else f"_th{float(override):g}"))
pickle.dump(log, open(run / f"stages_{tag}.pkl", "wb"))
print("hops", len(log), "audio s", len(audio) / sr)
