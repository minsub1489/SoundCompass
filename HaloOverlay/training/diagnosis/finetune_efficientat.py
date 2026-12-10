"""Fine-tune EfficientAT mn10 on public scenes + game/footstep clips (last two feature blocks + classifier).

Evaluates on data_val, held-out HaloTest mixed footsteps, and the 100-scene synthetic test. Saves
weights/efficientat_mn10_finetuned.pt. Usage: python diagnosis/finetune_efficientat.py
"""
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


def chunk(path, start=0.0, duration=1.0):
    x, sr = sf.read(str(path), start=int(max(0.0, start) * 48000), frames=int(duration * 48000),
                    dtype="float32", always_2d=True)
    mono = torch.from_numpy(x.mean(axis=1))
    if sr != SR:
        mono = AF.resample(mono, sr, SR)
    mono = mono[:SR]
    return F.pad(mono, (0, SR - len(mono))).numpy()


def public_rows(split, per_class=200):
    d = pd.read_csv(ME / split / "labels.csv")
    if per_class:
        d = d.groupby("cls").head(per_class)
    X, Y = [], []
    for r in d.itertuples():
        X.append(chunk(ME / split / r.wav, r.onset - 0.05))
        Y.append(r.cls)
    return np.stack(X), Y


def game_rows():
    d = pd.read_csv(ME / "diagnosis" / "surround71" / "collect_train" / "labels.csv")
    d = d[d.clean45 | d.file.astype(str).str.startswith("halomix_")]
    X, Y = [], []
    for r in d.itertuples():
        path = ME / "diagnosis" / "surround71" / "collect_train" / "clips" / r.file
        X.append(chunk(path, 0.25))
        Y.append(r.cls)
    return np.stack(X), Y


def onehot(labels):
    y = np.zeros((len(labels), len(CLASSES)), np.float32)
    for i, c in enumerate(labels):
        y[i, CLASSES.index(c)] = 1
    return y


Xp, Yp = public_rows("data_train", per_class=200)
Xg, Yg = game_rows()
Xv, Yv = public_rows("data_val", per_class=None)
Xtr, ytr = np.concatenate([Xp, Xg]), onehot(Yp + Yg)
Xva, yva = Xv, onehot(Yv)
print("train", Xtr.shape, "val", Xva.shape, flush=True)

model = get_model(width_mult=1.0, pretrained_name="mn10_as").to(dev)
model.classifier[5] = torch.nn.Linear(1280, len(CLASSES)).to(dev)
mel = AugmentMelSTFT(n_mels=128, sr=SR, win_length=800, hopsize=320).to(dev)
for p in model.parameters():
    p.requires_grad = False
for block in (model.features[15], model.features[16], model.classifier):
    for p in block.parameters():
        p.requires_grad = True
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-4)
pos = torch.tensor(ytr.mean(0), device=dev)
lossf = torch.nn.BCEWithLogitsLoss(pos_weight=((1 - pos) / pos.clamp(min=1e-3)).sqrt())
Xt, Yt = torch.tensor(Xtr).to(dev), torch.tensor(ytr).to(dev)
Xv_t, Yv_t = torch.tensor(Xva).to(dev), torch.tensor(yva).to(dev)


def forward(x):
    if x.dim() == 1:
        x = x[None]
    x = F.pad(x, (0, 10 * SR - x.shape[1]))
    return model(mel(x).unsqueeze(1))[0]


best, best_state, best_ep = -1.0, None, -1
for ep in range(3):
    model.train(); mel.train()
    perm = torch.randperm(len(Xt), device=dev)
    for i in range(0, len(perm), 16):
        b = perm[i:i + 16]
        opt.zero_grad()
        lossf(forward(Xt[b]), Yt[b]).backward()
        opt.step()
    model.eval(); mel.eval()
    with torch.no_grad():
        pred = forward(Xv_t).argmax(1)
        acc = float((pred == Yv_t.argmax(1)).float().mean())
    print(f"epoch {ep}: val top-1 {acc:.3f}", flush=True)
    if acc > best:
        best, best_ep = acc, ep
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
model.load_state_dict(best_state); model.eval(); mel.eval()
print(f"best epoch {best_ep} val {best:.3f}", flush=True)

# held-out HaloTest mixed footsteps
d = pd.read_csv(ME / "diagnosis" / "surround71" / "collect_halomix_val" / "labels.csv")
Xh = np.stack([chunk(ME / "diagnosis" / "surround71" / "collect_halomix_val" / "clips" / r.file, 0.25) for r in d.itertuples()])
with torch.no_grad():
    ph = forward(torch.tensor(Xh).to(dev)).argmax(1).cpu().numpy()
print("halomix_val footstep top-1:", float((np.array(CLASSES)[ph] == d.cls.values).mean()), f"({int((np.array(CLASSES)[ph] == d.cls.values).sum())}/{len(d)})", flush=True)

# 100 synthetic scenes, same chunk rule as evaluate.py (50 ms before first onset)
d2 = pd.read_csv(ME / "data_test2_binaural" / "labels.csv").groupby("scene").head(1).head(100)
X2, Y2 = [], []
for r in d2.itertuples():
    X2.append(chunk(ME / "data_test2_binaural" / r.wav, r.onset - 0.05))
    Y2.append(r.cls)
with torch.no_grad():
    p2 = np.array(CLASSES)[forward(torch.tensor(np.stack(X2)).to(dev)).argmax(1).cpu().numpy()]
print("synthetic100 class_acc:", float((p2 == np.array(Y2)).mean()), flush=True)

torch.save({"state": best_state, "classes": CLASSES}, ME / "weights" / "efficientat_mn10_finetuned.pt")
print("saved", ME / "weights" / "efficientat_mn10_finetuned.pt", flush=True)
