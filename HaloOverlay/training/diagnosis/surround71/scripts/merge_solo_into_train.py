"""Fold clean Lvl_SoloTest clips into collect_train, holding every 5th clip out for collect_solo_val.

Run after cut_map_clips.py collect_solo. Drops earlier solo_ rows so reruns stay idempotent, backs up
collect_train/labels.csv once, and clears the cached EfficientAT training embeddings.
"""
import shutil
from pathlib import Path

import pandas as pd

base = Path(__file__).resolve().parents[1]
solo = base / "collect_solo"
train = base / "collect_train"
held = base / "collect_solo_val"

clean = pd.read_csv(solo / "labels.csv")
clean = clean[clean.clean45].sort_values("file").reset_index(drop=True)
(train / "clips").mkdir(exist_ok=True)
(held / "clips").mkdir(exist_ok=True)

train_rows, held_rows = [], []
for i, r in clean.iterrows():
    name = "solo_" + r.file
    row = r.copy()
    row["file"] = name
    if i % 5 == 0:
        shutil.copy(solo / "clips" / r.file, held / "clips" / name)
        held_rows.append(row)
    else:
        shutil.copy(solo / "clips" / r.file, train / "clips" / name)
        train_rows.append(row)

labels_path = train / "labels.csv"
backup = train / "labels_before_solo.csv"
if not backup.exists():
    shutil.copy(labels_path, backup)
labels = pd.read_csv(labels_path)
labels = labels[~labels.file.astype(str).str.startswith("solo_")]
pd.concat([labels, pd.DataFrame(train_rows)], ignore_index=True).to_csv(labels_path, index=False)
pd.DataFrame(held_rows).to_csv(held / "labels.csv", index=False)

for p in (base.parent / "game_feats").glob("efficientat_mn10_train_*.npz"):
    p.unlink()
print(f"solo clean {len(clean)}: train +{len(train_rows)}, held out {len(held_rows)}")
print("train classes", pd.DataFrame(train_rows).groupby("cls").size().to_dict())
print("held classes", pd.DataFrame(held_rows).groupby("cls").size().to_dict())
