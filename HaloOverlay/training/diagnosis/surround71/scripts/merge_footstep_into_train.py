"""Fold clean Lvl_FootstepTest clips into collect_train, holding every 5th clip out for collect_footstep_val.

Same idea as merge_solo_into_train.py, but the source is the footstep-only map (Concrete/Gravel/Heels).
collect_test keeps Wood as the unseen-surface test. Clears the cached EfficientAT training embeddings.
"""
import shutil
from pathlib import Path

import pandas as pd

base = Path(__file__).resolve().parents[1]
src = base / "collect_footstep"
train = base / "collect_train"
held = base / "collect_footstep_val"

clean = pd.read_csv(src / "labels.csv")
clean = clean[clean.clean45].sort_values("file").reset_index(drop=True)
(train / "clips").mkdir(parents=True, exist_ok=True)
(held / "clips").mkdir(parents=True, exist_ok=True)

train_rows, held_rows = [], []
for i, r in clean.iterrows():
    name = "foot_" + r.file
    row = r.copy()
    row["file"] = name
    if i % 5 == 0:
        shutil.copy(src / "clips" / r.file, held / "clips" / name)
        held_rows.append(row)
    else:
        shutil.copy(src / "clips" / r.file, train / "clips" / name)
        train_rows.append(row)

labels_path = train / "labels.csv"
backup = train / "labels_before_footstep.csv"
if not backup.exists():
    shutil.copy(labels_path, backup)
labels = pd.read_csv(labels_path)
labels = labels[~labels.file.astype(str).str.startswith("foot_")]
pd.concat([labels, pd.DataFrame(train_rows)], ignore_index=True).to_csv(labels_path, index=False)
pd.DataFrame(held_rows).to_csv(held / "labels.csv", index=False)

for p in (base.parent / "game_feats").glob("efficientat_mn10_train_*.npz"):
    p.unlink()
print(f"footstep clean {len(clean)}: train +{len(train_rows)}, held out {len(held_rows)}")
print("held classes", pd.DataFrame(held_rows).groupby("cls").size().to_dict())
