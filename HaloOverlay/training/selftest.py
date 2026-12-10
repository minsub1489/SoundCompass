"""Assert-based checks for the metrics, the matching and the GCC-PHAT baseline.  .venv/Scripts/python selftest.py"""
import tempfile
from pathlib import Path

import numpy as np

import evaluate as ev
import gen_scenes as gs
from adapters.gcc_phat import Adapter, gcc_phat_itd

# angle helpers
assert ev.ang_err(170, -170) == 20
assert ev.fold_front(150) == 30 and ev.fold_front(-120) == -60 and ev.fold_front(45) == 45
assert ev.front_back_confused(30, 150) == 1.0 and ev.front_back_confused(140, 150) == 0.0
assert np.isnan(ev.front_back_confused(80, 95))  # near-lateral truths are excluded
assert ev.dist_bin(4.9) == "near" and ev.dist_bin(5.0) == "mid" and ev.dist_bin(15.0) == "far"
assert ev.az_region(-170) == "back" and ev.az_region(100) == "side"

# an always-front model scores 0.5 balanced front/back accuracy whatever the rear share; one output caps recall
import pandas as pd  # noqa: E402

gt = np.array([20.0, 40.0, 160.0, -150.0, -30.0, 170.0])
pred = ev.fold_front(gt)
toy = pd.DataFrame(dict(scene=[0, 1, 2, 3, 4, 4], n_events=[1, 1, 1, 1, 2, 2], n_preds=1, matched=[True] * 5 + [False],
                        azimuth=gt, front_back=ev.front_back_confused(pred, gt)))
assert ev.front_back_balanced(toy) == 0.5
toy["front_back"] = ev.front_back_confused(gt, gt)
assert ev.front_back_balanced(toy) == 1.0
m = ev.score_rows(toy.assign(acoustics="dry", pred_distance=np.nan, az_err=np.nan, pred_class=None, cls="Dog"), False, False, False)
assert m["recall_cap"] == 5 / 6 and m["event_recall"] == 5 / 6, m

# matching: the class match wins over a closer angle
m = ev.match([{"class": "Dog", "azimuth": 10, "distance": None}],
             [{"cls": "Gunshot", "azimuth": 10}, {"cls": "Dog", "azimuth": 90}])
assert m == [None, 0], m
# a prediction without class goes to the chunk's own event (event 0), not to the nearest one
m = ev.match([{"class": None, "azimuth": 10, "distance": None}],
             [{"cls": "Gunshot", "azimuth": 90}, {"cls": "Dog", "azimuth": 10}])
assert m == [0, None], m

# GCC-PHAT sign: right channel leading by 0.4 ms -> positive ITD
sr = 48000
rng = np.random.default_rng(0)
s = rng.standard_normal(sr)
d = int(0.0004 * sr)
itd, peak = gcc_phat_itd(np.r_[np.zeros(d), s[:-d]], s, sr)
assert abs(itd - 0.0004) < 2e-5 and peak > 0.5, (itd, peak)

# end to end with Steam Audio: dry noise at known azimuths, baseline within 12 deg after front folding
ad = Adapter(device="cpu")
with tempfile.TemporaryDirectory() as tmp:
    for az in (-150, -90, -45, 0, 30, 70, 120):
        noise = (rng.standard_normal(sr) * 0.05).astype(np.float32)
        out, _, _ = gs.spatialize(noise, "dry", float(az), 0.0, 2.0, 0.1, Path(tmp), f"t{az}")
        p = ad.predict(out[: int(1.1 * sr)], sr)["azimuth"]
        err = float(ev.ang_err(ev.fold_front(p), ev.fold_front(az)))
        assert err < 12, (az, p, err)

# amplitude-panned stereo (no ITD) goes through the pan-law branch, not the zero-ITD answer
for az in (-150, -60, 0, 30, 80):
    p = ad.predict(gs.pan_stereo(rng.standard_normal(sr).astype(np.float32) * 0.05, az), sr)["azimuth"]
    assert ev.ang_err(p, ev.fold_front(az)) < 2, (az, p)

# oracle predictions must score perfectly through the whole pipeline
data = Path(__file__).parent / "data_test"
if (data / "labels.csv").exists():
    import pandas as pd

    lab = pd.read_csv(data / "labels.csv")

    class Oracle:
        def __init__(self):
            self.calls = -4  # run() makes 3 untimed warm-up calls first; the 4th call is scene 0
            self.scenes = [g for _, g in lab.groupby("scene", sort=True)]

        def predict(self, audio, sr):
            self.calls += 1
            g = self.scenes[max(self.calls, 0)]
            return [{"class": r.cls, "azimuth": r.azimuth, "distance": r.distance} for r in g.itertuples()]

    df, times, _ = ev.run(Oracle(), data, 1.0)
    s, _ = ev.summarize(df, times, None)
    o = s[s.axis == "overall"].iloc[0]
    assert o.event_recall == 1 and o.recall_cap == 1 and o.class_acc == 1 and o.class_acc_matched == 1 and o.class_macro_f1 == 1, o
    assert o.az_mae < 1e-9 and o.front_back_rate == 0 and o.dist_bin_acc == 1 and o.dist_mae_m < 1e-9, o
else:
    print("skip oracle check: run gen_scenes.py --n 12 --out data_test first")

print("selftest OK")
