"""Check whether the fine-tuned EfficientAT predicts Footstep for everything (collapse test)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio.functional as AF

ROOT = Path(__file__).resolve().parents[3]
AN = ROOT / "HaloOverlay" / "analyzer"
sys.path.insert(0, str(AN))
sys.path.insert(0, str(ROOT / "HaloOverlay" / "training"))
from adapters._common import CLASSES  # noqa: E402
from halo_analyzer.models.efficientat.model import get_model  # noqa: E402
from halo_analyzer.models.efficientat.preprocess import AugmentMelSTFT  # noqa: E402

ME = ROOT / "HaloOverlay" / "training"
SR = 32000
dev = "cuda"


def chunk(path, start=0.25):
    x, sr = sf.read(str(path), start=int(start * 48000), frames=48000, dtype="float32", always_2d=True)
    mono = torch.from_numpy(x.mean(axis=1))
    mono = AF.resample(mono, sr, SR) if sr != SR else mono
    return F.pad(mono[:SR], (0, SR - min(len(mono), SR))).numpy()


model = get_model(width_mult=1.0, pretrained_name="mn10_as").to(dev)
model.classifier[5] = torch.nn.Linear(1280, len(CLASSES)).to(dev)
ck = torch.load(ME / "weights" / "efficientat_mn10_finetuned.pt", map_location="cpu", weights_only=False)
model.load_state_dict(ck["state"])
model.eval()
mel = AugmentMelSTFT(n_mels=128, sr=SR, win_length=800, hopsize=320).to(dev).eval()


def predict(path):
    x = torch.tensor(chunk(path), device=dev)[None]
    x = F.pad(x, (0, 10 * SR - x.shape[1]))
    with torch.no_grad():
        logits = model(mel(x).unsqueeze(1))[0]
    return CLASSES[int(logits.argmax(1))]


sets = {
    "halomix_val(footstep)": ME / "diagnosis" / "surround71" / "collect_halomix_val",
    "footstep_val(clean)": ME / "diagnosis" / "surround71" / "collect_footstep_val",
    "map_other": ME / "diagnosis" / "surround71" / "collect_map",
    "test_other": ME / "diagnosis" / "surround71" / "collect_test",
}
for name, run in sets.items():
    d = pd.read_csv(run / "labels.csv")
    if name == "map_other":
        d = d[d.clean45 & (d.cls != "Footstep")]
    if name == "test_other":
        d = d[d.clean45 & (d.cls != "Footstep")]
    preds = [predict(run / "clips" / r.file) for r in d.itertuples()]
    n = len(preds)
    fs = sum(p == "Footstep" for p in preds)
    acc = sum(p == c for p, c in zip(preds, d.cls)) / n if n else float("nan")
    print(f"{name}: n={n} footstep_pred={fs}/{n} ({fs/n:.2f}) top1_acc={acc:.3f}")
