"""H5 distance + H4 ILD cue: what level and inter-channel cues the test chunks actually carry (reads wavs, writes nothing else).
Chunk = the evaluate.py chunk (1 s from 50 ms before the first onset), single-event scenes only."""
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent

def chunk(d, r):
    x, sr = sf.read(str(d / r.wav), dtype="float64", always_2d=True)
    a = max(0, int((r.onset - 0.05) * sr))
    return x[a:a + sr], sr

def ild_hi(x, sr, fmin=2000):
    X = np.fft.rfft(x, axis=0); f = np.fft.rfftfreq(len(x), 1 / sr)
    e = (np.abs(X[f >= fmin]) ** 2).sum(0)
    return 10 * np.log10((e[1] + 1e-20) / (e[0] + 1e-20))

def iv_lateral(x):
    """broadband pseudo-FOA intensity the PSELDNets adapter feeds: I_y/I_w with W=(L+R)/2, Y=(L-R)/2"""
    w, y = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
    return float((w * y).sum() / ((w * w).sum() + 1e-20))

rows = []
for s in ["data_test2_binaural", "data_test2_pan"]:
    d = HERE / s
    lab = pd.read_csv(d / "labels.csv")
    for r in lab[lab.condition == "single"].itertuples():
        x, sr = chunk(d, r)
        rms = np.sqrt((x ** 2).mean() + 1e-20)
        rows.append(dict(set=s, scene=r.scene, cls=r.cls, acoustics=r.acoustics, az=r.azimuth, dist=r.distance, dist_bin=r.dist_bin,
                         level_db=20 * np.log10(rms), ild_hi_db=ild_hi(x, sr), iv_lat=iv_lateral(x)))
df = pd.DataFrame(rows)
df.to_csv(OUT / "h5_distance_cues.csv", index=False)

print("== distance: Spearman(level_db, distance) on single scenes (negative = louder when nearer) ==")
for (s, ac), g in df.groupby(["set", "acoustics"]):
    rho = spearmanr(g.level_db, g.dist).statistic
    # a 1-parameter level->distance oracle: rank-inverted level, scored like evaluate.py (dist_bin acc)
    bins = pd.qcut(-g.level_db, 3, labels=["near", "mid", "far"])
    print(f"{s:22s} {ac:9s} n={len(g):3d} rho={rho:+.3f}  bin_acc_by_level_tercile={np.mean(bins.astype(str).values == g.dist_bin.values):.3f}")
b = df[(df.set == "data_test2_binaural") & (df.acoustics != "dry")]
print(f"binaural non-dry pooled rho={spearmanr(b.level_db, b.dist).statistic:+.3f}")
# per-class level (normalised at 1 m so class mismatch shouldn't matter): within-class rho
print("within-class rho (binaural non-dry):", b.groupby("cls").apply(lambda g: round(spearmanr(g.level_db, g.dist).statistic, 2)).to_dict())

print("\n== lateral cues vs sin(az) on dry single scenes (Pearson) ==")
for s, g in df[df.acoustics == "dry"].groupby("set"):
    sa = np.sin(np.radians(g.az))
    print(f"{s:22s} ILD>2k vs sin(az) r={np.corrcoef(g.ild_hi_db, sa)[0,1]:+.3f}  pseudo-FOA I_y/I_w vs sin(az) r={np.corrcoef(g.iv_lat, sa)[0,1]:+.3f}"
          f"  I_y/I_w at |az|>60: mean |.|={g.iv_lat[np.abs(sa) > 0.87].abs().mean():.3f}")
