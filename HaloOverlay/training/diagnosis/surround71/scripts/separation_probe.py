"""Would separating sounds before classification help? Compares, on data71 (synthetic 7.1) multi-source scenes:

  mix     the analyzer today: classify the mono mix, pair the k-th class (by score) with the k-th surround peak
  steer   cheap spatial separation: per surround peak, mix only the speakers facing it, classify that, one class per peak

Window: 1 s from 50 ms before the last onset of the scene, so every listed sound has started; a sound counts only if it
plays for at least 0.2 s of the window. A sound is found when an output has its class and lies within 30 degrees.
Usage: python separation_probe.py [classifier] [threshold]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

AN = Path(__file__).resolve().parents[5] / "HaloOverlay" / "analyzer"
ME = AN.parents[1] / "HaloOverlay" / "training"
sys.path.insert(0, str(AN))
from halo_analyzer.adapters import class_scores, load_adapter, overlay_scores  # noqa: E402
from halo_analyzer.surround import LAYOUT_71, surround_peaks  # noqa: E402

clf_name = sys.argv[1] if len(sys.argv) > 1 else "head_clap_general"
th = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
CLASS_MAP = {"Whoosh": "Throwable", "MetalHit": "Throwable", "Hiss": "Throwable"}
clf = load_adapter(clf_name, ME, "cuda")
wrap = lambda a: (a + 180.0) % 360.0 - 180.0


def classes(x, sr, k):
    s = overlay_scores(class_scores(clf.predict(x, sr)), CLASS_MAP)
    return [c for c, v in sorted(s.items(), key=lambda kv: -kv[1]) if v >= th][:k]


def steer(window, az):
    g = np.zeros(window.shape[1], np.float32)
    for ch, a in LAYOUT_71.items():
        if a is not None:
            g[ch] = max(0.0, np.cos(np.radians(wrap(a - az)))) ** 4
    return (window @ g / g.sum())[:, None]


labels = pd.read_csv(ME / "data71" / "labels.csv")
res = {"mix": [0, 0, 0, 0], "steer": [0, 0, 0, 0]}  # found, class anywhere, outputs, outputs that match a sound
n_true = 0
for scene, ev in labels[labels.condition == "multi"].groupby("scene"):
    audio, sr = sf.read(str(ME / "data71" / ev.wav.iloc[0]), dtype="float32", always_2d=True)
    t0 = max(ev.onset) - 0.05
    window = audio[int(t0 * sr):int(t0 * sr) + sr]
    active = ev[ev.offset >= t0 + 0.2]
    if len(window) < sr or active.empty:
        continue
    n_true += len(active)
    peaks = [az for az, _ in surround_peaks(window, sr)]
    if not peaks:
        continue
    cl = classes(window.mean(axis=1, keepdims=True), sr, 3)
    outs = {"mix": [(c, peaks[k] if k < len(peaks) else peaks[0]) for k, c in enumerate(cl)],
            "steer": [(c[0], az) for az in peaks if (c := classes(steer(window, az), sr, 1))]}
    for name, out in outs.items():
        r = res[name]
        for _, e in active.iterrows():
            r[0] += any(c == e.cls and abs(wrap(az - e.azimuth)) <= 30 for c, az in out)
            r[1] += any(c == e.cls for c, _ in out)
        r[2] += len(out)
        r[3] += sum(any(c == e.cls and abs(wrap(az - e.azimuth)) <= 30 for _, e in active.iterrows()) for c, az in out)

print(f"{clf_name} threshold {th}: {n_true} active sounds in multi scenes")
for name, (found, cls_any, n_out, good) in res.items():
    print(f"  {name:5s} found (class + within 30 deg) {found / n_true:.3f}, class present {cls_any / n_true:.3f}, "
          f"outputs {n_out}, outputs that match a sound {good / max(n_out, 1):.3f}")
