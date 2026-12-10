"""Play rendered scenes on the default output device and print their ground truth.

  .venv/Scripts/python play.py 17            # scene 17
  .venv/Scripts/python play.py 0 5 9 --data data
  .venv/Scripts/python play.py --list-devices
Use headphones: the scenes are binaural.
"""
import argparse
from pathlib import Path

import pandas as pd
import sounddevice as sd
import soundfile as sf

HERE = Path(__file__).resolve().parent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenes", nargs="*", type=int)
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--device", default=None, help="output device index or name (see --list-devices)")
    ap.add_argument("--list-devices", action="store_true")
    a = ap.parse_args(argv)
    if a.list_devices:
        print(sd.query_devices())
        return
    data = Path(a.data)
    labels = pd.read_csv(data / "labels.csv")
    for sid in a.scenes:
        g = labels[labels.scene == sid]
        if g.empty:
            raise SystemExit(f"no scene {sid} in {data / 'labels.csv'}")
        r0 = g.iloc[0]
        print(f"scene {sid}: {r0.condition}, {r0.acoustics}, bg={r0.bg_type}, snr={r0.snr_db}")
        for r in g.itertuples():
            print(f"  {r.cls:<10} az {r.azimuth:7.1f}  el {r.elevation:5.1f}  {r.distance:5.1f} m ({r.dist_bin})  {r.onset:.2f}-{r.offset:.2f} s")
        x, sr = sf.read(str(data / r0.wav), dtype="float32")
        sd.play(x, sr, device=a.device)
        sd.wait()
        # Later: a loopback capture path goes here. Record the game's output while it plays (e.g. WASAPI
        # loopback via the `soundcard` or `pyaudiowpatch` package), save it next to the scene and evaluate
        # that recording with the same labels.csv - this measures the device/OS mixing chain, not the game.


if __name__ == "__main__":
    main()
