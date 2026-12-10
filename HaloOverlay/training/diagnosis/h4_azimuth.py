"""H4: azimuth error structure of every spatial model on single-event scenes, HRTF vs SADIE vs pan (read only).
Lateral angle = asin(sin az) folds front/back; sign agreement shows a left/right flip, slope/offset a mapping error."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent

def lat(a):
    return np.degrees(np.arcsin(np.clip(np.sin(np.radians(a)), -1, 1)))

rows = []
sets = ["data_test2_binaural", "data_test2_pan", "data_test2_sadie"]
models = sorted(p.name for p in (HERE / "results_v2/data_test2_binaural").glob("*_cuda"))
fig, axes = plt.subplots(len(sets), 11, figsize=(33, 9), squeeze=False)
k = 0
for m in models:
    dfs = {}
    for s in sets:
        f = HERE / "results_v2" / s / m / "per_event.csv"
        if f.exists():
            d = pd.read_csv(f)
            d = d[(d.condition == "single") & d.pred_azimuth.notna()]
            if len(d):
                dfs[s] = d
    if not dfs:
        continue
    for si, s in enumerate(sets):
        if s not in dfs:
            continue
        d = dfs[s]
        g, p = lat(d.azimuth.values), lat(d.pred_azimuth.values)
        big = np.abs(g) > 10
        slope, icpt = np.polyfit(g, p, 1)
        for ac in ["all", "dry"]:
            sel = np.ones(len(d), bool) if ac == "all" else (d.acoustics == "dry").values
            gg, pp = g[sel], p[sel]
            b = np.abs(gg) > 10
            rows.append(dict(model=m.replace("_cuda", ""), set=s.replace("data_test2_", ""), acoustics=ac, n=int(sel.sum()),
                             lat_mae=np.abs(pp - gg).mean(), lat_mae_if_flipped=np.abs(-pp - gg).mean(),
                             sign_agree=(np.sign(pp[b]) == np.sign(gg[b])).mean(), slope=np.polyfit(gg, pp, 1)[0],
                             offset=np.polyfit(gg, pp, 1)[1], corr=np.corrcoef(gg, pp)[0, 1],
                             frac_pred_at_pm90=(np.abs(np.abs(pp) - 90) < 3).mean(), frac_pred_near0=(np.abs(pp) < 3).mean()))
        ax = axes[si, k]
        dry = (d.acoustics == "dry").values
        ax.scatter(g[~dry], p[~dry], s=4, c="0.6"); ax.scatter(g[dry], p[dry], s=6, c="C3")
        ax.plot([-90, 90], [-90, 90], "k:", lw=0.8); ax.set_xlim(-92, 92); ax.set_ylim(-92, 92)
        ax.set_title(f"{m.replace('_cuda','')[:22]}\n{s.replace('data_test2_','')}", fontsize=7)
    k += 1
for a in axes.ravel():
    a.tick_params(labelsize=6)
fig.supxlabel("true lateral angle (deg)"); fig.supylabel("predicted lateral angle (deg); red = dry")
fig.tight_layout(); fig.savefig(OUT / "h4_lateral_scatter.png", dpi=80)
out = pd.DataFrame(rows)
out.to_csv(OUT / "h4_azimuth.csv", index=False)
print(out[out.acoustics == "all"].to_string(index=False, float_format="%.2f"))
print(out[out.acoustics == "dry"].to_string(index=False, float_format="%.2f"))
