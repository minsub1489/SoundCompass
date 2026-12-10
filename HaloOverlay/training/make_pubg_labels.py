"""Turn the PUBG BGG dataset (real in-game gunshots, github.com/junwoopark92/PUBG-Gun-Sound-Dataset) into a
labels.csv that evaluate.py reads:  .venv/Scripts/python evaluate.py <adapter> --data real_game/pubg_bgg

File names are <gun>_<distance>m_<direction>_<n>.mp3. Direction front/right/back/left -> azimuth 0/90/180/-90;
"center" is the player's own gun (azimuth 0, condition own_gun); "None" files are silence and are skipped.
The onset is where the clip first reaches -30 dB of its peak (the shot), so the 1 s chunk holds the shot.
"""
import csv
import re
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE / "real_game" / "pubg_bgg"
AZ = {"front": 0.0, "right": 90.0, "back": 180.0, "left": -90.0, "center": 0.0}
NAME = re.compile(r"(?P<gun>.+)_(?P<dist>\d+)m_(?P<dir>[a-z]+)_(?P<n>\d+)\.mp3$")


def dist_bin(d):
    return "near" if d < 5 else "mid" if d < 15 else "far"


def main():
    rows = []
    for i, f in enumerate(sorted((ROOT / "gun_sound_v2").glob("*.mp3"))):
        m = NAME.match(f.name)
        if not m:  # "..._None_None_..." silence clips
            continue
        x, sr = sf.read(str(f), dtype="float32", always_2d=True)
        mono = np.abs(x.mean(axis=1))
        onset = int(np.flatnonzero(mono >= mono.max() * 10 ** (-30 / 20))[0]) / sr
        d = float(m["dist"])
        rows.append(dict(scene=i, wav=f"gun_sound_v2/{f.name}", condition="own_gun" if m["dir"] == "center" else "enemy",
                         acoustics="pubg", bg_type="game", snr_db="game", n_events=1, master_gain_db=0.0, event=0,
                         cls="Gunshot", file=f.name, azimuth=AZ[m["dir"]], elevation=0.0, distance=d, dist_bin=dist_bin(d),
                         onset=round(onset, 3), offset=round(len(x) / sr, 3), side_check="", gun=m["gun"]))
    with open(ROOT / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} labelled clips -> {ROOT / 'labels.csv'}")


if __name__ == "__main__":
    main()
