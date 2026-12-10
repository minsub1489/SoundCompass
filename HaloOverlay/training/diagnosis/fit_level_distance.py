"""Fit the level -> distance line used by adapters/gcc_phat.py on the validation renders (never on a test set):
log10(distance) = A + B * chunk_level_dBFS, over non-dry single/bg scenes, chunk cut as in evaluate.py.

  py diagnosis/fit_level_distance.py [--data data_val]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(HERE / "data_val"))
a = ap.parse_args()
d = Path(a.data)
lab = pd.read_csv(d / "labels.csv")
lab = lab[(lab.condition != "multi") & (lab.acoustics != "dry")]
lv = []
for r in lab.itertuples():
    x, sr = sf.read(str(d / r.wav), dtype="float64", always_2d=True)
    s = max(0, int((r.onset - 0.05) * sr))
    lv.append(20 * np.log10(np.sqrt((x[s:s + sr] ** 2).mean()) + 1e-20))
lv = np.array(lv)
ld = np.log10(lab.distance.values)
binof = lambda m: np.where(m < 5, "near", np.where(m < 15, "mid", "far"))
# regressing log-distance on level shrinks the slope (noisy x); fitting level on log-distance and inverting keeps the
# spread, which is what the near/mid/far bins need. Both are printed; the adapter uses the inverted fit.
B1, A1 = np.polyfit(lv, ld, 1)
k, c = np.polyfit(ld, lv, 1)
A, B = -c / k, 1 / k
for name, (a_, b_) in {"log d ~ level": (A1, B1), "level ~ log d, inverted": (A, B)}.items():
    pred = np.clip(10 ** (a_ + b_ * lv), 1.0, 40.0)
    print(f"{name:24s} A={a_:.4f} B={b_:.5f}  bin acc {np.mean(binof(pred) == lab.dist_bin.values):.3f}"
          f"  median |log10 err| {np.median(np.abs(np.log10(pred / lab.distance.values))):.3f}")
print(f"n={len(lab)}, Spearman(level, distance) {spearmanr(lv, lab.distance).statistic:+.3f}; pure inverse-distance law: B=-0.05")
