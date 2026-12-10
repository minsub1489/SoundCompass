"""Handcrafted-feature footstep detector: RandomForest on spectral/envelope features.

Train on collect_train (clean + footstep-map + HaloTest mixed footsteps), test on held-out HaloTest mixed footsteps
(collect_halomix_val) and clean footsteps (collect_footstep_val), with other classes from collect_test/collect_map
as negatives. Usage: python train_footstep_detector.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score

base = Path(__file__).resolve().parents[1]


def feats(x, sr):
    x = x.mean(axis=1).astype(np.float64)
    rms = np.sqrt(np.mean(x ** 2) + 1e-12)
    peak = np.max(np.abs(x)) + 1e-12
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    edges = np.geomspace(50, min(16000, 0.45 * sr), 11)
    bands = np.array([spec[(freqs >= lo) & (freqs < hi)].sum() for lo, hi in zip(edges[:-1], edges[1:])])
    band_db = 10 * np.log10(bands + 1e-12)
    band_db -= band_db.mean()
    total = spec.sum() + 1e-12
    centroid = float((freqs * spec).sum() / total)
    bandwidth = float(np.sqrt(((freqs - centroid) ** 2 * spec).sum() / total))
    cum = np.cumsum(spec)
    rolloff = float(freqs[np.searchsorted(cum, 0.85 * cum[-1])]) if cum[-1] > 0 else 0.0
    flatness = float(np.exp(np.mean(np.log(spec + 1e-12))) / (np.mean(spec) + 1e-12))
    zcr = float(np.mean(np.abs(np.diff(np.sign(x))) > 0))
    env = np.abs(x)
    win = max(1, int(0.01 * sr))
    env = np.convolve(env, np.ones(win) / win, mode="same")
    emax = env.max() + 1e-12
    above = env > 0.1 * emax
    peak_pos = float(np.argmax(env) / len(env))
    attack = float(np.argmax(above) / sr) if above.any() else 1.0
    last = np.where(above)[0]
    length = float((last[-1] - last[0]) / sr) if len(last) > 1 else 0.0
    decay = float((last[-1] - np.argmax(env)) / sr) if len(last) > 1 else 0.0
    n_peaks = int(np.sum((env[1:-1] > env[:-2]) & (env[1:-1] > env[2:]) & (env[1:-1] > 0.3 * emax)))
    e = env - env.mean()
    ac = np.correlate(e, e, mode="full")[len(e) - 1:]
    ac /= ac[0] + 1e-12
    lo = int(0.15 * sr); hi = min(len(ac), int(1.0 * sr))
    periodicity = float(ac[lo:hi].max()) if hi > lo else 0.0
    bands_e = bands / (total)
    return np.concatenate([[np.log(rms + 1e-12), np.log(peak / (rms + 1e-12)), centroid / sr, bandwidth / sr,
                            rolloff / sr, flatness, zcr, peak_pos, attack, length, decay, n_peaks, periodicity],
                           band_db, bands_e])


def rows(split, base_dir, pred=None):
    d = pd.read_csv(base_dir / split / "labels.csv")
    if pred is not None:
        d = d[pred(d)]
    out = []
    for r in d.itertuples():
        x, sr = sf.read(str(base_dir / split / "clips" / r.file), dtype="float32", always_2d=True)
        a = int(0.25 * sr)
        out.append((feats(x[a:a + sr], sr), 1 if r.cls == "Footstep" else 0, split, r.cls))
    return out


train = rows("collect_train", base, lambda d: d.clean45 | d.file.astype(str).str.startswith("halomix_"))
train = [r for r in train if r[1] == 1 or r[0] is not None]
# footstep extras from the clean map are already in collect_train as foot_ rows; halomix as halomix_ rows
test_sets = {
    "halomix_val": rows("collect_halomix_val", base),
    "footstep_val": rows("collect_footstep_val", base),
    "test_other": rows("collect_test", base, lambda d: d.clean45 & (d.cls != "Footstep")),
    "map_other": rows("collect_map", base, lambda d: d.clean45 & (d.cls != "Footstep")),
}
Xtr = np.stack([r[0] for r in train]); ytr = np.array([r[1] for r in train])
print("train", Xtr.shape, "pos", int(ytr.sum()))
clf = RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=0, n_jobs=-1)
clf.fit(Xtr, ytr)
for name, data in test_sets.items():
    X = np.stack([r[0] for r in data]); y = np.array([r[1] for r in data])
    p = clf.predict_proba(X)[:, 1]
    pred = p >= 0.5
    print(f"{name}: n={len(y)} pos={int(y.sum())} auc={roc_auc_score(y, p):.3f} acc={accuracy_score(y, pred):.3f} "
          f"prec={precision_score(y, pred, zero_division=0):.3f} rec={recall_score(y, pred):.3f} f1={f1_score(y, pred):.3f}")
