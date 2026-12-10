"""H4: how much of the lateral error a post-hoc monotone recalibration removes (2-fold CV over single-event scenes,
cubic fit true_lateral = f(pred_lateral)). Estimates the 'fixable by mapping' part; read only."""
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent.parent
lat = lambda a: np.degrees(np.arcsin(np.clip(np.sin(np.radians(np.asarray(a, float))), -1, 1)))
rows = []
for s in ("data_test2_binaural", "data_test2_pan"):
    for d in sorted((HERE / "results_v2" / s).glob("*_cuda")):
        df = pd.read_csv(d / "per_event.csv")
        df = df[(df.condition == "single") & df.pred_azimuth.notna()].reset_index(drop=True)
        if not len(df):
            continue
        g, p = lat(df.azimuth), lat(df.pred_azimuth)
        fold = df.scene.values % 2
        err = np.zeros(len(df))
        for k in (0, 1):
            c = np.polyfit(p[fold != k], g[fold != k], 3)
            err[fold == k] = np.abs(np.clip(np.polyval(c, p[fold == k]), -90, 90) - g[fold == k])
        rows.append(dict(set=s.replace("data_test2_", ""), model=d.name.replace("_cuda", ""), lat_mae=np.abs(p - g).mean(), calibrated_cv=err.mean()))
out = pd.DataFrame(rows).pivot(index="model", columns="set", values=["lat_mae", "calibrated_cv"]).round(1)
print(out.to_string()); out.to_csv(Path(__file__).with_suffix(".csv"))
