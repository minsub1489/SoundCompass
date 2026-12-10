"""Flag keyword-selected training clips whose audio does not look like their class, using CLAP zero-shot.

  python clap_flags.py [--top 3]        (GPU machine; writes train_sfx/clap_flags.csv)

Only sources labelled by search words or titles are checked (freesound, epidemic, sonniss); human-labelled
datasets (FSD50K, ESC-50, UrbanSound8K) are trusted. A clip is flagged when its own class is not among
CLAP's top `--top` classes. collect_sfx.py manifest then moves flagged clips to split "drop".
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adapters._common import CLASSES  # noqa: E402
from adapters.clap_general import Adapter as Clap  # noqa: E402, I001

CHECKED = {"freesound", "epidemic", "sonniss"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=3)
    a = ap.parse_args()
    clap = Clap("cuda" if torch.cuda.is_available() else "cpu")
    rows = [r for r in csv.DictReader(open(HERE / "train_sfx/manifest.csv", encoding="utf-8")) if r["source"] in CHECKED]
    out = []
    for k, r in enumerate(rows):
        try:
            x, sr = sf.read(str(HERE / "train_sfx" / r["file"]), dtype="float32", always_2d=True, frames=-1)
        except Exception as e:  # unreadable here: leave it unflagged, the manifest already checked decoding
            print("skip", r["id"], e, file=sys.stderr)
            continue
        x = x[: 10 * sr].mean(axis=1)
        x = resample_poly(x, 48000, sr).astype(np.float32) if sr != 48000 else x
        with torch.no_grad():
            feats = clap.proc(audio=x, sampling_rate=48000, return_tensors="pt").to(clap.device)
            e = clap.model.get_audio_features(**feats)
            e = e if torch.is_tensor(e) else e.pooler_output
            sim = (clap.text @ torch.nn.functional.normalize(e, dim=-1)[0]).cpu().numpy()
        order = [CLASSES[i] for i in np.argsort(-sim)]
        rank = order.index(r["cls"]) + 1
        out.append(dict(id=r["id"], cls=r["cls"], source=r["source"], clap_rank=rank, clap_top1=order[0],
                        flag=int(rank > a.top)))
        if (k + 1) % 500 == 0:
            print(f"{k + 1}/{len(rows)}", flush=True)
    with open(HERE / "train_sfx/clap_flags.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for src in sorted(CHECKED):
        s = [o for o in out if o["source"] == src]
        print(f"{src:10s} checked {len(s):5d} flagged {sum(o['flag'] for o in s):5d}")
    for c in CLASSES:
        s = [o for o in out if o["cls"] == c]
        print(f"  {c:11s} flagged {sum(o['flag'] for o in s):4d}/{len(s)}")


if __name__ == "__main__":
    main()
