"""H4: controlled azimuth sweep. Dry noise burst and one held-out gunshot rendered at -180..165 deg (15 deg steps,
elevation 0, 2 m) with the HRTF and the stereo-pan layout, into diagnosis/sweep/ only. Every spatial adapter
predicts the original and the left/right-swapped chunk.

  .venv/Scripts/python diagnosis/h4_sweep.py     -> diagnosis/h4_sweep.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

HERE = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_scenes as gs  # noqa: E402
from evaluate import load_adapter  # noqa: E402

SR = gs.SR
AZS = list(range(-180, 180, 15))
SW = OUT / "sweep"
SW.mkdir(exist_ok=True)
rng = np.random.default_rng(7)
noise = (rng.standard_normal(SR) * 0.05).astype(np.float32)
gun_path = [p for c, p in gs.catalog("test2") if c == "Gunshot"][0]
gun = gs.dry_clip(gun_path, np.random.default_rng(1), 1.0)
signals = {"noise": noise, "gunshot": gun}

chunks = {}
for layout in ("binaural", "pan"):
    gs.LAYOUT = layout
    for sname, mono in signals.items():
        for az in AZS:
            f = SW / f"{layout}_{sname}_{az:+04d}.wav"
            if not f.exists():
                out, _, _ = gs.spatialize(mono, "dry", float(az), 0.0, 2.0, 0.1, SW, f"t_{layout}_{sname}_{az}")
                sf.write(str(f), out, SR, subtype="FLOAT")
            x, _ = sf.read(str(f), dtype="float32", always_2d=True)
            chunks[(layout, sname, az)] = x[int(0.05 * SR):int(1.05 * SR)]

rows = []
for name in ("gcc_phat", "pseldnets_einv2_htsat", "pseldnets_accdoa_htsat", "pseldnets_maccdoa_passt", "dspast", "dcase2025_seld",
             "einseld_einv2", "spatial_ast"):
    try:
        ad = load_adapter(name, "cuda")
    except Exception as e:  # missing repo/weights on this PC: record and go on
        print(f"skip {name}: {type(e).__name__}: {e}")
        continue
    for (layout, sname, az), x in chunks.items():
        for swap in (False, True):
            p = ad.predict(x[:, ::-1].copy() if swap else x, SR)
            p = p[0] if isinstance(p, list) else p
            rows.append(dict(model=name, layout=layout, signal=sname, az=az, swapped=swap, pred=p["azimuth"]))
    print(f"done {name}", flush=True)
    del ad
df = pd.DataFrame(rows)
df.to_csv(OUT / "h4_sweep.csv", index=False)


def lat(a):
    return np.degrees(np.arcsin(np.clip(np.sin(np.radians(np.asarray(a, float))), -1, 1)))


df["gt_lat"] = lat(df.az)
df["pred_lat"] = lat(df.pred)
summ = []
for (m, lay, sw), g in df.groupby(["model", "layout", "swapped"]):
    gt = -g.gt_lat if sw else g.gt_lat  # a swapped input should mirror the answer
    summ.append(dict(model=m, layout=lay, swapped=sw, lat_mae=np.abs(g.pred_lat - gt).mean(),
                     slope=np.polyfit(gt, g.pred_lat, 1)[0], offset=np.polyfit(gt, g.pred_lat, 1)[1],
                     rear_pred_share=(np.abs(((g.pred + 180) % 360) - 180) > 90).mean()))
s = pd.DataFrame(summ)
print(s.to_string(index=False, float_format="%.2f"))
s.to_csv(OUT / "h4_sweep_summary.csv", index=False)
