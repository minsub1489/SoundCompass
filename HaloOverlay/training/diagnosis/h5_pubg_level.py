"""H5: does the level cue that ranks distance in the synthetic set also rank it in real PUBG recordings?
Chunk as evaluate.py (1 s from 50 ms before the labelled onset). Enemy shots only (own gun is at 0 m). Read only."""
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
from scipy.stats import spearmanr
HERE = Path(__file__).resolve().parent.parent
d = HERE / "real_game/pubg_bgg"
lab = pd.read_csv(d / "labels.csv")
lab = lab[lab.condition == "enemy"]
lv = []
for r in lab.itertuples():
    x, sr = sf.read(str(d / r.wav), dtype="float64", always_2d=True)
    a = max(0, int((r.onset - 0.05) * sr))
    lv.append(20 * np.log10(np.sqrt((x[a:a + sr] ** 2).mean()) + 1e-20))
lab = lab.assign(level_db=lv)
print(f"enemy shots n={len(lab)}, distances {sorted(lab.distance.unique())}")
print(f"pooled Spearman(level, distance) = {spearmanr(lab.level_db, lab.distance).statistic:+.3f}")
w = lab.groupby("gun").apply(lambda g: spearmanr(g.level_db, g.distance).statistic if g.distance.nunique() > 1 else np.nan, include_groups=False)
print(f"within-gun rho: median {w.median():+.3f}, IQR {w.quantile(.25):+.3f}..{w.quantile(.75):+.3f}, guns {w.notna().sum()}")
print(lab.groupby("distance").level_db.describe()[["count", "mean", "std"]].round(1).to_string())
lab.to_csv(Path(__file__).with_suffix(".csv"), index=False)
