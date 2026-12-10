"""H3/H7: class accuracy split by condition, acoustics, SNR and class from existing per_event.csv (read only).
Also the "multi" class_acc decomposition: unmatched events count as wrong, so class_acc(multi) <= recall(multi)."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
R = HERE / "results_v2"
CLS_MODELS = ["head_clap_general", "head_efficientat_mn10", "clap_general", "eat", "panns_cnn14", "efficientat_mn10"]


def load(s, m):
    f = R / s / f"{m}_cuda" / "per_event.csv"
    return pd.read_csv(f) if f.exists() else None


# ---- H3: condition x acoustics, SNR, bg type ----
for m in ("head_clap_general", "clap_general"):
    d = load("data_test2_binaural", m)
    d["ok"] = d.pred_class == d.cls
    print(f"\n== {m}: class acc, condition x acoustics (test2 binaural) ==")
    print(d.pivot_table(index="condition", columns="acoustics", values="ok", aggfunc="mean").round(3).to_string())
    bg = d[d.condition == "bg"]
    print("bg scenes by SNR:", bg.groupby("snr_db").ok.mean().round(3).to_dict())
    print("bg scenes by type:", bg.groupby("bg_type").ok.mean().round(3).to_dict())
    mu = d[d.condition == "multi"]
    print(f"multi: recall {mu.matched.mean():.3f}, class acc {mu.ok.mean():.3f}, class acc among matched {mu[mu.matched].ok.mean():.3f},"
          f" mean preds/scene {mu.drop_duplicates('scene').n_preds.mean():.2f} vs mean events {mu.drop_duplicates('scene').n_events.mean():.2f}")
    print("multi, event 0 (chunk start) vs later events acc:", mu.groupby(mu.event.clip(upper=1)).ok.mean().round(3).to_dict())

# ---- H7: Gunshot on synthetic vs PUBG, per-class accuracy ----
rows, per_cls = [], {}
for m in CLS_MODELS:
    d = load("data_test2_binaural", m)
    p = load("pubg_bgg", m) if (R / "pubg_bgg").exists() else None
    if p is None:
        f = HERE / "results_pubg" / f"pubg_{m}_cuda" / "per_event.csv"
        p = pd.read_csv(f) if f.exists() else None
    s = d[d.condition == "single"]
    acc = (s.pred_class == s.cls).groupby(s.cls).mean()
    per_cls[m] = acc
    one = d[d.condition != "multi"]
    g_pred_share = (one.pred_class == "Gunshot").mean()
    g_prec = (one[one.pred_class == "Gunshot"].cls == "Gunshot").mean()
    r = dict(model=m, single_acc=(s.pred_class == s.cls).mean(), gunshot_single=acc.get("Gunshot"),
             gunshot_single_dry=(s[(s.cls == "Gunshot") & (s.acoustics == "dry")].pred_class == "Gunshot").mean(),
             gunshot_pred_share_test2=g_pred_share, gunshot_precision_test2=g_prec, macro_single=acc.mean(),
             worst3=", ".join(f"{k} {v:.2f}" for k, v in acc.sort_values().head(3).items()))
    if p is not None:
        r["pubg_acc"] = (p.pred_class == "Gunshot").mean()
        r["pubg_pred_top_other"] = p[p.pred_class != "Gunshot"].pred_class.value_counts(normalize=True).head(2).round(2).to_dict()
        r["pubg_own_gun"] = (p[p.condition == "own_gun"].pred_class == "Gunshot").mean()
        r["pubg_enemy"] = (p[p.condition == "enemy"].pred_class == "Gunshot").mean()
    rows.append(r)
out = pd.DataFrame(rows)
print("\n== H7: Gunshot on synthetic single scenes vs real PUBG ==")
print(out.to_string(index=False, float_format="%.3f"))
out.to_csv(OUT / "h7_gunshot.csv", index=False)
pc = pd.DataFrame(per_cls).round(3)
print("\n== single-scene accuracy per class (test2 binaural, 20 scenes per class) ==")
print(pc.to_string())
pc.to_csv(OUT / "h7_per_class.csv")
