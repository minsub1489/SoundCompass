"""H7: PUBG-BGG test files that also sit in the training manifest (HF nicjia371/gunshots repackages BGG).
Name match + local normalised cross-correlation of the audio (1.0 = same waveform)."""
import glob, re
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
from scipy.signal import correlate
HERE = Path(__file__).resolve().parent.parent

def local(a, b):
    c = correlate(b, a, mode="valid"); e = np.convolve(b ** 2, np.ones(len(a)), "valid")
    return float((np.abs(c) / np.sqrt((a ** 2).sum() * e + 1e-20)).max())

m = pd.read_csv(HERE / "train_sfx/manifest.csv")
p = pd.read_csv(HERE / "real_game/pubg_bgg/labels.csv")
pset = set(p.file.str.rsplit(".", n=1).str[0])
rows = []
for f, s in zip(m.file, m.split):
    stem = Path(f).stem
    mm = re.search(r"_\d+_([a-z0-9]+_\d+m_[a-z]+_\d+)$", stem)
    if mm and mm.group(1) in pset:
        a = sf.read(str(HERE / "train_sfx" / f), always_2d=True)[0].mean(1)
        b = sf.read(str(HERE / "real_game/pubg_bgg/gun_sound_v2" / (mm.group(1) + ".mp3")), always_2d=True)[0].mean(1)
        gun = mm.group(1).split("_")[0]
        other = sorted(x for x in glob.glob(str(HERE / "real_game/pubg_bgg/gun_sound_v2/*_0m_center_*.mp3")) if Path(x).name.split("_")[0] != gun)[0]
        c = sf.read(other, always_2d=True)[0].mean(1)
        rows.append(dict(train_file=stem, pubg_file=mm.group(1), split=s, xcorr_same=local(a, b), xcorr_other_gun=local(a, c)))
df = pd.DataFrame(rows)
df.to_csv(Path(__file__).with_suffix(".csv"), index=False)
print(df.describe().round(3).to_string()); print(df.split.value_counts().to_dict())
print("PUBG guns covered by leaked clips:", sorted({r.split("_")[0] for r in df.pubg_file}))
