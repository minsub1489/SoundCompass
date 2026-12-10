"""Fold HaloTest mixed footstep clips into collect_train (domain adaptation), holding every 5th out.

Source: collect_map/labels.csv, class Footstep, clean45 may be False (the map is dense on purpose).
Held-out clips go to collect_halomix_val. Clears the cached EfficientAT training embeddings.
"""
import shutil
from pathlib import Path

import pandas as pd

base = Path(__file__).resolve().parents[1]
src = base / "collect_map"
train = base / "collect_train"
held = base / "collect_halomix_val"

mix = pd.read_csv(src / "labels.csv")
mix = mix[mix.cls == "Footstep"].sort_values("file").reset_index(drop=True)
(train / "clips").mkdir(parents=True, exist_ok=True)
(held / "clips").mkdir(parents=True, exist_ok=True)

train_rows, held_rows = [], []
for i, r in mix.iterrows():
    name = "halomix_" + r.file
    row = r.copy()
    row["file"] = name
    if i % 5 == 0:
        shutil.copy(src / "clips" / r.file, held / "clips" / name)
        held_rows.append(row)
    else:
        shutil.copy(src / "clips" / r.file, train / "clips" / name)
        train_rows.append(row)

labels_path = train / "labels.csv"
backup = train / "labels_before_halomix.csv"
if not backup.exists():
    shutil.copy(labels_path, backup)
labels = pd.read_csv(labels_path)
labels = labels[~labels.file.astype(str).str.startswith("halomix_")]
pd.concat([labels, pd.DataFrame(train_rows)], ignore_index=True).to_csv(labels_path, index=False)
pd.DataFrame(held_rows).to_csv(held / "labels.csv", index=False)

for p in (base.parent / "game_feats").glob("efficientat_mn10_train_*.npz"):
    p.unlink()
print(f"halomix footsteps {len(mix)}: train +{len(train_rows)}, held out {len(held_rows)}")
