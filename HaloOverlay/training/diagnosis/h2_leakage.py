"""H2: source-recording leakage across train/val/test in train_sfx/manifest.csv (read only)."""
import re
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent.parent
m = pd.read_csv(HERE / "train_sfx/manifest.csv", dtype=str)
m = m[m.split != "drop"]

def base(r):
    if isinstance(r.fs_src, str) and r.fs_src:
        return f"fs:{r.fs_src}"
    i = r.id
    if r.source == "epidemic":  # lit_train_<rec>-batch<k>_<seg>_<n>: segments of one Epidemic recording
        return "ep:" + re.sub(r"_\d+_\d+$", "", i.split(":", 1)[1])
    if r.source == "gunshots":
        return "gs:" + re.sub(r"[_\- ]?\(?\d+\)?$", "", Path(r.file).stem)
    if r.source == "sonniss":
        return "so:" + re.sub(r"[_\- ]?\d+$", "", Path(r.file).stem)
    return r.id

m["rec"] = [base(r) for r in m.itertuples()]
g = m.groupby("rec").split.agg(lambda s: tuple(sorted(set(s))))
cross = g[g.map(len) > 1]
print(f"recordings {len(g)}, spanning >1 split: {len(cross)}")
print(cross.value_counts().to_string())
leak = m[m.rec.isin(cross.index)]
print("\nclips in cross-split recordings by source/split:")
print(pd.crosstab(leak.source, leak.split))
print("\nexamples:")
for rec in list(cross.index)[:8]:
    print(rec, m[m.rec == rec][["cls", "split", "file"]].values.tolist()[:4])
# same recording under two classes
cc = m.groupby("rec").cls.nunique()
print(f"\nrecordings carrying >1 class: {(cc > 1).sum()}")
print("\nsource mix per split (share):")
print(pd.crosstab(m.source, m.split, normalize="columns").round(3))
m.to_csv(Path(__file__).with_suffix(".csv"), index=False)
