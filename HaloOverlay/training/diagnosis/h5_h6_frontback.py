"""H5/H6: front-back metric behaviour per model and recall caps, from existing per_event.csv (read only)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from evaluate import wrap180, front_back_confused

R = HERE / "results_v2" / "data_test2_binaural"
rows = []
for d in sorted(R.glob("*_cuda")):
    df = pd.read_csv(d / "per_event.csv")
    s = df[(df.condition == "single") & df.pred_azimuth.notna()]
    if not len(s):
        continue
    gt, pr = s.azimuth.values, s.pred_azimuth.values
    fb = s.front_back
    rear_gt = np.abs(wrap180(gt)) > 90
    rear_pr = np.abs(wrap180(pr)) > 90
    # constant "always front" predictor = fold the truth onto the front
    fold = np.where(rear_gt, np.sign(gt) * 180 - gt, gt)
    fb_fold = np.nanmean(front_back_confused(fold, gt))
    m = df[df.condition == "multi"]
    rows.append(dict(model=d.name, n=len(s), fb_rate=fb.mean(), fb_on_front_gt=fb[~rear_gt].mean(), fb_on_rear_gt=fb[rear_gt].mean(),
                     pred_rear_share=rear_pr.mean(), gt_rear_share=rear_gt[~np.isnan(fb)].mean(), fb_always_front=fb_fold,
                     max_preds_multi=m.n_preds.max(), mean_preds_multi=m.drop_duplicates('scene').n_preds.mean(), recall_multi=m.matched.mean()))
out = pd.DataFrame(rows)
print(out.to_string(index=False, float_format="%.3f"))
out.to_csv(Path(__file__).with_suffix(".csv"), index=False)
