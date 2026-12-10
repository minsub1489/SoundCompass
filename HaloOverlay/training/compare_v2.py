"""One table across the fixed test sets (results_v2/<set>/<adapter>_cuda/summary.csv, written by run_v2.sh).

  .venv/Scripts/python compare_v2.py        -> results_v2/COMPARISON_v2.md (+ .csv)

Sets: data_test2_binaural / _sadie / _pan = the same 960 scenes from held-out human-labelled recordings,
rendered with Steam Audio's default HRTF, the SADIE H12 HRTF, and stereo amplitude panning; data = the original
92-recording game-asset set; pubg_bgg = real PUBG gunshot recordings (every event is a Gunshot, so pubg_gunshot_recall
is one-class recall, not accuracy over 16 classes). Direction is scored on single-event scenes. front_back_bal = mean of
front- and rear-truth hemisphere accuracy (0.5 = always one hemisphere). recall_cap_multi = the recall a model can reach
with the number of outputs it gives (1/n_events for a one-output model).
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results_v2"
SETS = {"data_test2_binaural": "hrtf", "data_test2_sadie": "sadie", "data_test2_pan": "pan", "data": "asset92", "pubg_bgg": "pubg"}


def val(s, axis, value, col):
    r = s[(s.axis == axis) & (s.value.astype(str) == str(value))]
    return float(r[col].iloc[0]) if len(r) else float("nan")


def main():
    rows = {}
    for set_dir, tag in SETS.items():
        for d in sorted((RES / set_dir).glob("*_cuda")):
            if not (d / "summary.csv").exists():
                continue
            s = pd.read_csv(d / "summary.csv")
            name = json.loads((d / "speed.json").read_text())["name"]
            r = rows.setdefault(name, {"model": name})
            if tag == "pubg":
                r["pubg_gunshot_recall"] = val(s, "overall", "all", "class_acc")
                r["pubg_enemy_az_fold"] = val(s, "condition", "enemy", "az_folded_mae")
                r["pubg_dist_rho"] = val(s, "overall", "all", "dist_spearman")
                continue
            r[f"{tag}_cls_single"] = val(s, "condition", "single", "class_acc")
            r[f"{tag}_cls_all"] = val(s, "overall", "all", "class_acc")
            r[f"{tag}_az_fold_single"] = val(s, "condition", "single", "az_folded_mae")
            if tag == "hrtf":
                r["hrtf_f1"] = val(s, "overall", "all", "class_macro_f1")
                r["hrtf_front_back"] = val(s, "condition", "single", "front_back_rate")
                r["hrtf_front_back_bal"] = val(s, "condition", "single", "front_back_bal_acc")
                r["hrtf_cls_matched_multi"] = val(s, "condition", "multi", "class_acc_matched")
                r["hrtf_az_fold_multi"] = val(s, "condition", "multi", "az_folded_mae")
                r["hrtf_recall_multi"] = val(s, "condition", "multi", "event_recall")
                r["hrtf_recall_cap_multi"] = val(s, "condition", "multi", "recall_cap")
                r["hrtf_dist_rho"] = val(s, "overall", "all", "dist_spearman")
                r["hrtf_dist_bin"] = val(s, "overall", "all", "dist_bin_acc")
    df = pd.DataFrame(rows.values())
    df.to_csv(RES / "COMPARISON_v2.csv", index=False)
    cls = df[df.get("hrtf_cls_single").notna()].sort_values("hrtf_cls_single", ascending=False) if "hrtf_cls_single" in df else df
    az = df[df.get("hrtf_az_fold_single").notna()].sort_values("hrtf_az_fold_single") if "hrtf_az_fold_single" in df else df
    f = lambda d, cols: d[[c for c in cols if c in d]].to_markdown(index=False, floatfmt=".3f")
    md = ["# Model comparison v2 (fixed test environment)", "", __doc__.split("\n\n", 1)[1].strip(), "",
          "## Sound class (accuracy)", "",
          f(cls, ["model", "hrtf_cls_single", "hrtf_cls_all", "hrtf_f1", "sadie_cls_single", "pan_cls_single",
                  "hrtf_cls_matched_multi", "asset92_cls_single", "asset92_cls_all", "pubg_gunshot_recall"]), "",
          "## Direction (front-folded azimuth error, degrees; single-event scenes unless noted)", "",
          f(az, ["model", "hrtf_az_fold_single", "sadie_az_fold_single", "pan_az_fold_single", "asset92_az_fold_single",
                 "hrtf_front_back", "hrtf_front_back_bal", "hrtf_az_fold_multi", "hrtf_recall_multi", "hrtf_recall_cap_multi",
                 "pubg_enemy_az_fold"]), "",
          "## Distance (non-dry scenes)", "",
          f(df[df.get("hrtf_dist_rho", pd.Series(dtype=float)).notna()] if "hrtf_dist_rho" in df else df,
            ["model", "hrtf_dist_rho", "hrtf_dist_bin", "pubg_dist_rho"]), ""]
    (RES / "COMPARISON_v2.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
