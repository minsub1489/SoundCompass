"""The analyzer pipeline itself on data71 multi-source scenes: same window and scoring as separation_probe.py.

Each scene gets a fresh Analyzer fed three silent windows, then the 1 s window from 50 ms before the last onset.
Also times Analyzer.process on that window (the hop that classifies every peak).
Usage: python pipeline_multi.py [classifier]
"""
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

AN = Path(__file__).resolve().parents[5] / "HaloOverlay" / "analyzer"
ME = AN.parents[1] / "HaloOverlay" / "training"
sys.path.insert(0, str(AN))
from halo_analyzer.adapters import load_adapter  # noqa: E402
from halo_analyzer.pipeline import Analyzer, AnalyzerConfig  # noqa: E402

clf = load_adapter(sys.argv[1] if len(sys.argv) > 1 else "head_clap_general", ME, "cuda")
cfg = json.load(open(AN / "analyzer.json", encoding="utf-8"))
wrap = lambda a: (a + 180.0) % 360.0 - 180.0
labels = pd.read_csv(ME / "data71" / "labels.csv")
found = cls_any = n_true = n_out = good = 0
times, n_events = [], []
for scene, ev in labels[labels.condition == "multi"].groupby("scene"):
    audio, sr = sf.read(str(ME / "data71" / ev.wav.iloc[0]), dtype="float32", always_2d=True)
    t0 = max(ev.onset) - 0.05
    window = audio[int(t0 * sr):int(t0 * sr) + sr]
    active = ev[ev.offset >= t0 + 0.2]
    if len(window) < sr or active.empty:
        continue
    an = Analyzer(clf, None, None, AnalyzerConfig(**cfg))
    for i in range(3):
        an.process(np.zeros_like(window), sr, 0.1 * i)
    start = time.perf_counter()
    _, events = an.process(window, sr, 0.3)
    times.append((time.perf_counter() - start) * 1000)
    out = [(e.cls, e.az) for e in events]
    n_events.append(len(out))
    n_true += len(active)
    for _, e in active.iterrows():
        found += any(c == e.cls and abs(wrap(az - e.azimuth)) <= 30 for c, az in out)
        cls_any += any(c == e.cls for c, _ in out)
    n_out += len(out)
    good += sum(any(c == e.cls and abs(wrap(az - e.azimuth)) <= 30 for _, e in active.iterrows()) for c, az in out)
print(f"{n_true} active sounds: found {found / n_true:.3f}, class present {cls_any / n_true:.3f}, outputs {n_out}, "
      f"outputs that match a sound {good / max(n_out, 1):.3f}")
print(f"process() on the classifying hop: median {statistics.median(times):.0f} ms, p90 {sorted(times)[int(0.9 * (len(times) - 1))]:.0f} ms, "
      f"max {max(times):.0f} ms; events per hop {np.bincount(n_events).tolist()}")
