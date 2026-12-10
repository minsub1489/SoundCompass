"""Tune the halo analyzer's onset gate, class threshold and distance bins on ModelEval scenes.

evaluate.py feeds one chunk per scene starting at the onset, so an onset gate never sees a background there.
This streams each whole scene (after LEAD_S of silence) through halo_analyzer.pipeline.Analyzer, the real code
path, window by window. Classifier scores and directions do not depend on the gate settings, so they are
computed once per window (cache step, GPU) and every grid point replays them (grid step, CPU).

  python tune_gates.py cache --data data --classifier efficientat_mn10 --spatial gcc_phat --device cuda --out cache_bin.pkl
  python tune_gates.py cache --data data71 --classifier efficientat_mn10 --device cuda --out cache_71.pkl
  python tune_gates.py grid cache_bin.pkl cache_71.pkl --out results/tune_gates
"""
import argparse
import itertools
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("HALO_ANALYZER", str(HERE.parents[1] / "HaloOverlay" / "analyzer")))
import halo_analyzer.pipeline as pipeline  # noqa: E402
from halo_analyzer.adapters import as_list, class_scores, load_adapter  # noqa: E402
from halo_analyzer.surround import surround_peaks  # noqa: E402

LEAD_S, WINDOW_S, HOP_S = 1.5, 1.0, 0.1


def scene_windows(path):
    """[(scene time at window end, window)] with LEAD_S of silence in front, same cut as halo_analyzer.audio.Windower."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = np.concatenate([np.zeros((int(LEAD_S * sr), x.shape[1]), np.float32), x])
    w, h = int(WINDOW_S * sr), int(HOP_S * sr)
    return sr, [(end / sr - LEAD_S, x[end - w:end]) for end in range(w, len(x) + 1, h)]


def cache(args):
    labels = pd.read_csv(Path(args.data) / "labels.csv")
    classifier = load_adapter(args.classifier, HERE, args.device)
    spatial = None if args.spatial == "none" else load_adapter(args.spatial, HERE, args.device)
    scenes, start = {}, time.perf_counter()
    for k, (scene, rows) in enumerate(labels.groupby("scene")):
        sr, windows = scene_windows(Path(args.data) / rows["wav"].iloc[0])
        entries = []
        for t, x in windows:
            scores = class_scores(classifier.predict(x.mean(axis=1, keepdims=True), sr))
            if x.shape[1] >= 6:
                direction = surround_peaks(x, sr)
            else:
                direction = as_list(spatial.predict(x, sr)) if spatial else []
            entries.append((t, scores, direction))
        scenes[int(scene)] = entries
        if (k + 1) % 50 == 0:
            print(f"{k + 1} scenes, {time.perf_counter() - start:.0f} s", flush=True)
    with open(args.out, "wb") as f:
        pickle.dump({"data": str(args.data), "spatial": args.spatial, "scenes": scenes}, f)


class Replay:
    """Stands in for the classifier, the spatial adapter and surround_peaks, answering from the cache."""

    def __init__(self):
        self.scores, self.direction = {}, []

    def peaks(self, window, sr):
        return self.direction


def run(cached, labels, data_dir, config, spatial_name):
    replay = Replay()
    classifier = type("C", (), {"predict": lambda self, a, sr: {"class": None, "scores": replay.scores}})()
    spatial = type("S", (), {"predict": lambda self, a, sr: replay.direction})()
    pipeline.surround_peaks = replay.peaks
    analyzer = pipeline.Analyzer(classifier, spatial if spatial_name != "none" else None, spatial_name, config)
    tracks, session_t = [], 0.0
    for scene, rows in labels.groupby("scene"):
        sr, windows = scene_windows(Path(data_dir) / rows["wav"].iloc[0])
        analyzer.onset = pipeline.OnsetGate(rise_db=config.rise_db)  # a new place: gate and tracks start over,
        analyzer.tracker, analyzer.active, analyzer.bins = pipeline.Tracker(), False, {}  # distance refs carry on
        seen = set()
        for (t, scores, direction), (_, x) in zip(cached["scenes"][int(scene)], windows):
            replay.scores, replay.direction = scores, direction
            _, events = analyzer.process(x, sr, session_t + t)
            for e in events:
                if e.id not in seen:
                    seen.add(e.id)
                    tracks.append(dict(scene=int(scene), t=t, cls=e.cls, az=e.az, fb=e.fb, dist_bin=e.dist_bin))
        session_t += LEAD_S + 5.0
    return pd.DataFrame(tracks)


def wrap(a):
    return (np.asarray(a) + 180.0) % 360.0 - 180.0


def score(tracks, labels):
    """Event-level: a label is found when a new track of its class appears 0..1.1 s after its onset."""
    hits, used = [], set()
    for _, g in labels.iterrows():
        cand = tracks[(tracks.scene == g.scene) & (tracks.cls == g.cls) & (tracks.t >= g.onset) & (tracks.t <= g.onset + 1.1)]
        cand = cand[~cand.index.isin(used)]
        if len(cand):
            i = cand.index[0]
            used.add(i)
            hits.append(dict(g, pred_az=cand.at[i, "az"], pred_fb=cand.at[i, "fb"], pred_bin=cand.at[i, "dist_bin"]))
    false = 0
    for i, tr in tracks.iterrows():
        if i in used:
            continue
        g = labels[(labels.scene == tr.scene) & (labels.cls == tr.cls) & (labels.onset - 0.1 <= tr.t) & (tr.t <= labels.offset + 0.5)]
        false += g.empty  # a re-detection of a sound that is still playing is not a false alarm
    hits = pd.DataFrame(hits)
    recall = len(hits) / len(labels)
    precision = len(hits) / max(1, len(hits) + false)
    out = dict(recall=recall, precision=precision, f1=2 * recall * precision / max(1e-9, recall + precision),
               false_tracks=int(false), n_labels=len(labels))
    if len(hits):
        err = np.abs(wrap(hits.pred_az - hits.azimuth))
        folded = np.abs(wrap(np.where(np.abs(wrap(hits.azimuth)) > 90, np.sign(hits.azimuth) * 180 - hits.azimuth, hits.azimuth) -
                             hits.pred_az))
        trusted = hits.pred_fb >= 1.0
        out.update(az_mae=float(np.where(trusted, err, folded).mean()))
        attenuated = hits[(hits.acoustics != "dry") & hits.pred_bin.notna()]
        out.update(dist_bin_acc=float((attenuated.pred_bin == attenuated.dist_bin).mean()) if len(attenuated) else float("nan"),
                   dist_bin_n=len(attenuated))
    return out


def grid(args):
    rows = []
    for path in args.caches:
        cached = pickle.load(open(path, "rb"))
        data_dir = Path(cached["data"])
        data_dir = data_dir if data_dir.is_absolute() else HERE / data_dir
        labels = pd.read_csv(data_dir / "labels.csv")
        for rise, threshold in itertools.product(args.rise, args.threshold):
            config = pipeline.AnalyzerConfig(rise_db=rise, default_threshold=threshold)
            rows.append(dict(data=data_dir.name, rise_db=rise, threshold=threshold,
                             **score(run(cached, labels, data_dir, config, cached["spatial"]), labels)))
            print(rows[-1], flush=True)
        best = max((r for r in rows if r["data"] == data_dir.name), key=lambda r: r["f1"])
        for near, mid in args.bins:
            config = pipeline.AnalyzerConfig(rise_db=best["rise_db"], default_threshold=best["threshold"], near_db=near, mid_db=mid)
            rows.append(dict(data=data_dir.name, rise_db=best["rise_db"], threshold=best["threshold"], near_db=near, mid_db=mid,
                             **score(run(cached, labels, data_dir, config, cached["spatial"]), labels)))
            print(rows[-1], flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out / "grid.csv", index=False)
    (out / "grid.md").write_text(table.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8")
    print(table.to_markdown(index=False, floatfmt=".3f"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--data", required=True)
    c.add_argument("--classifier", default="efficientat_mn10")
    c.add_argument("--spatial", default="none")
    c.add_argument("--device", default="cuda")
    c.add_argument("--out", required=True)
    g = sub.add_parser("grid")
    g.add_argument("caches", nargs="+")
    g.add_argument("--rise", type=float, nargs="+", default=[6.0, 9.0, 12.0])
    g.add_argument("--threshold", type=float, nargs="+", default=[0.2, 0.3, 0.4])
    g.add_argument("--bins", type=lambda s: tuple(float(v) for v in s.split(",")), nargs="+", default=[(6, 18), (4, 12), (8, 24)])
    g.add_argument("--out", default=str(HERE / "results" / "tune_gates"))
    args = ap.parse_args()
    cache(args) if args.step == "cache" else grid(args)


if __name__ == "__main__":
    main()
