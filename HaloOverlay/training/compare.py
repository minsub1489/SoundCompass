"""Collect every results/<adapter>_<device>/ run into one comparison: results/COMPARISON.md (+ .csv).

  .venv/Scripts/python compare.py [--results results]

Accuracy tables use the CUDA runs (all scenes). The CPU-vs-GPU table compares speed and, on the scenes both
runs covered, whether the predictions agree (they should, up to fp16/TF32 rounding).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def load(res):
    runs = {}
    for d in sorted(res.iterdir()):
        if (d / "speed.json").exists():
            sp = json.loads((d / "speed.json").read_text())
            runs[(sp["adapter"], sp["device"])] = dict(speed=sp, summary=pd.read_csv(d / "summary.csv"),
                                                       events=pd.read_csv(d / "per_event.csv"))
    return runs


def pick(summary, axis, value, col):
    r = summary[(summary.axis == axis) & (summary.value.astype(str) == str(value))]
    return float(r[col].iloc[0]) if len(r) else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results"))
    a = ap.parse_args(argv)
    res = Path(a.results)
    runs = load(res)
    adapters = sorted({k[0] for k in runs}, key=lambda m: list(runs).index((m, "cuda")) if (m, "cuda") in runs else 99)
    gpu = {m: runs[(m, "cuda")] for m in adapters if (m, "cuda") in runs}

    acc_rows = []
    for m, r in gpu.items():
        s = r["summary"]
        acc_rows.append(dict(
            model=r["speed"]["name"],
            class_acc=pick(s, "overall", "all", "class_acc"), class_f1=pick(s, "overall", "all", "class_macro_f1"),
            class_acc_single=pick(s, "condition", "single", "class_acc"),
            class_acc_bg=pick(s, "condition", "bg", "class_acc"), class_acc_multi=pick(s, "condition", "multi", "class_acc"),
            az_mae=pick(s, "overall", "all", "az_mae"), az_folded_mae=pick(s, "overall", "all", "az_folded_mae"),
            az_within30=pick(s, "overall", "all", "az_within30"), front_back=pick(s, "overall", "all", "front_back_rate"),
            dist_bin_acc=pick(s, "overall", "all", "dist_bin_acc"), dist_mae_m=pick(s, "overall", "all", "dist_mae_m"),
            event_recall=pick(s, "overall", "all", "event_recall"), pred_precision=pick(s, "overall", "all", "pred_precision"),
        ))
    acc = pd.DataFrame(acc_rows)

    speed_rows = []
    for m in adapters:
        g, c = runs.get((m, "cuda")), runs.get((m, "cpu"))
        row = dict(model=(g or c)["speed"]["name"])
        if g:
            row.update(gpu_ms=g["speed"]["ms_per_chunk_mean"], gpu_p95=g["speed"]["ms_per_chunk_p95"],
                       vram_mb=g["speed"]["vram_peak_mb"])
        if c:
            row.update(cpu_ms=c["speed"]["ms_per_chunk_mean"], cpu_p95=c["speed"]["ms_per_chunk_p95"])
        if g and c:
            row["cpu_over_gpu"] = row["cpu_ms"] / row["gpu_ms"]
            ge = g["events"][g["events"].scene.isin(c["events"].scene)].reset_index(drop=True)
            ce = c["events"].reset_index(drop=True)
            same = ge.pred_class.astype(object).fillna("-") == ce.pred_class.astype(object).fillna("-")
            row["same_class_pct"] = 100 * float(same.mean())
            if ge.pred_azimuth.notna().any():
                row["az_diff_deg"] = float(np.nanmean(np.abs(((ge.pred_azimuth - ce.pred_azimuth) + 180) % 360 - 180)))
        speed_rows.append(row)
    speed = pd.DataFrame(speed_rows)

    cls_tab = {}
    az_tab = {}
    for m, r in gpu.items():
        s = r["summary"]
        name = r["speed"]["name"]
        if r["events"].pred_class.notna().any():
            cls_tab[name] = {v: pick(s, "cls", v, "class_acc") for v in sorted(s[s.axis == "cls"].value)}
        if r["events"].pred_azimuth.notna().any():
            az_tab[name] = {f"{ax}={v}": pick(s, ax, v, "az_folded_mae") for ax in ("acoustics", "condition", "az_region")
                            for v in s[s.axis == ax].value}
    cls_df = pd.DataFrame(cls_tab)
    az_df = pd.DataFrame(az_tab)

    acc.to_csv(res / "COMPARISON_accuracy.csv", index=False)
    speed.to_csv(res / "COMPARISON_speed.csv", index=False)
    f = lambda df: df.to_markdown(index=False, floatfmt=".3f")
    md = ["# Model comparison", "",
          "Synthetic binaural scenes (Steam Audio HRTF), 1 s chunk per scene. Accuracy from the CUDA runs (all scenes); "
          "CPU runs cover the first scenes only (see same_class_pct). NaN = the model does not output that quantity.", "",
          "## Accuracy (GPU runs)", "", f(acc), "",
          "## Speed: CPU vs GPU (laptop: i7-10710U 6C/12T vs GTX 1650 Max-Q 4 GB)", "",
          "ms per 1 s chunk incl. resampling and features; cpu_over_gpu = how many times slower on CPU; "
          "same_class_pct / az_diff_deg = agreement of CPU and GPU predictions on the same scenes.", "",
          f(speed), "",
          "## Class accuracy per class (GPU)", "", cls_df.to_markdown(floatfmt=".2f"), "",
          "## Front-folded azimuth error by axis, degrees (GPU)", "", az_df.to_markdown(floatfmt=".1f"), ""]
    (res / "COMPARISON.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
