"""data71 multi-source scenes streamed hop by hop through an Analyzer, like the live loopback.

Scored at the hop 0.6 s after the scene's last onset: the sounds still playing then (at least 0.2 s left) against
that hop's events. Found = an event with the sound's class within 30 degrees.
Usage: python stream_multi.py <classifier> <pipeline: current|HEAD> [class_delay_s]
HEAD imports the pipeline committed at git HEAD (from a copy in the scratch dir passed as PIPELINE_HEAD).
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

AN = Path(__file__).resolve().parents[5] / "HaloOverlay" / "analyzer"
ME = AN.parents[1] / "HaloOverlay" / "training"
sys.path.insert(0, str(AN))
from halo_analyzer.adapters import load_adapter  # noqa: E402
from halo_analyzer.audio import Windower  # noqa: E402

clf_name, which = sys.argv[1], sys.argv[2]
delay = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
if which == "HEAD":
    spec = importlib.util.spec_from_file_location("halo_analyzer.pipeline_head", os.environ["PIPELINE_HEAD"])
    P = importlib.util.module_from_spec(spec)
    P.__package__ = "halo_analyzer"
    spec.loader.exec_module(P)
else:
    from halo_analyzer import pipeline as P
cfg = json.load(open(AN / "analyzer.json", encoding="utf-8"))
if which != "HEAD":
    cfg["class_delay_s"] = delay
clf = load_adapter(clf_name, ME, "cuda")
wrap = lambda a: (a + 180.0) % 360.0 - 180.0
labels = pd.read_csv(ME / "data71" / "labels.csv")
found = cls_any = n_true = n_out = good = seen_any = 0
for scene, ev in labels[labels.condition == "multi"].groupby("scene"):
    audio, sr = sf.read(str(ME / "data71" / ev.wav.iloc[0]), dtype="float32", always_2d=True)
    # Lead-in: the first window needs 1 s and the onset gate a background, so the scene starts 2 s in.
    audio = np.concatenate([np.zeros((2 * sr, audio.shape[1]), np.float32), audio])
    ev = ev.assign(onset=ev.onset + 2.0, offset=ev.offset + 2.0)
    t_eval = max(ev.onset) + 0.6
    active = ev[(ev.onset <= t_eval) & (ev.offset >= t_eval + 0.2)]
    if active.empty or t_eval > len(audio) / sr:
        continue
    an = P.Analyzer(clf, None, None, P.AnalyzerConfig(**cfg))
    win, out, seen = Windower(), None, []
    for i in range(0, int(t_eval * sr) + sr // 100, sr // 100):
        for w in win.push(audio[i:i + sr // 100], sr):
            t = (win.next_emit - round(win.hop_s * sr)) / sr  # end time of this window in the scene
            _, events = an.process(w, sr, t)
            if max(ev.onset) <= t <= t_eval + 0.4:
                seen += [(e.cls, e.az) for e in events]
            if abs(t - t_eval) < 0.051:
                out = [(e.cls, e.az) for e in events]
    if out is None:
        continue
    n_true += len(active)
    for _, e in active.iterrows():
        found += any(c == e.cls and abs(wrap(az - e.azimuth)) <= 30 for c, az in out)
        cls_any += any(c == e.cls for c, _ in out)
    seen_any += sum(any(c == e.cls and abs(wrap(az - e.azimuth)) <= 30 for c, az in seen) for _, e in active.iterrows())
    n_out += len(out)
    good += sum(any(c == e.cls and abs(wrap(az - e.azimuth)) <= 30 for _, e in active.iterrows()) for c, az in out)
print(f"{clf_name} / {which} pipeline / delay {delay}: {n_true} sounds, found {found / n_true:.3f}, class present "
      f"{cls_any / n_true:.3f}, outputs {n_out}, outputs that match {good / max(n_out, 1):.3f}; found at any hop in the 1 s after the last onset {seen_any / n_true:.3f}")
