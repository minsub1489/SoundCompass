"""Top-1 accuracy of a classifier on the collected game clips (clean45 only), 1 s from 50 ms before the UE start,
and on the first 0.25 s (zero-padded like the analyzer's onset clip).

Usage: python eval_clips.py <classifier> [split ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "HaloOverlay" / "analyzer"))
from halo_analyzer.adapters import class_scores, load_adapter  # noqa: E402

clf_name, splits = sys.argv[1], sys.argv[2:] or ["test"]
clf = load_adapter(clf_name, ROOT / "HaloOverlay" / "training", "cuda")
base = Path(__file__).resolve().parents[1]
for split in splits:
    d = pd.read_csv(base / f"collect_{split}" / "labels.csv")
    d = d[d.clean45]
    hit = {1.0: [], 0.25: []}
    for r in d.itertuples():
        x, sr = sf.read(str(base / f"collect_{split}" / "clips" / r.file), dtype="float32", always_2d=True)
        chunk = x[int(0.25 * sr):int(1.25 * sr)]
        for L in hit:
            c = np.zeros_like(chunk)
            c[:int(L * sr)] = chunk[:int(L * sr)]
            s = class_scores(clf.predict(c, sr))
            hit[L].append(max(s, key=s.get) == r.cls)
    d = d.assign(h1=hit[1.0], h025=hit[0.25])
    print(f"{clf_name} on {split} ({len(d)} clips): top-1 1.0 s {d.h1.mean():.3f}, 0.25 s {d.h025.mean():.3f}")
    print("   per class 1.0 s:", {c: f"{g.h1.sum()}/{len(g)}" for c, g in d.groupby("cls")})
