"""Head trained on what the live analyzer classifies: the audio since a sound's onset, at the front of a 1 s window
and zero-padded (HaloOverlay/analyzer pipeline.Analyzer._since_onset), for every length from 0.15 s to the full 1 s.

Clips: per training scene, CROPS crops starting 50 ms (+-50 ms jitter) before the first onset, length uniform in
[0.15, 1.0] s. Validation: data_val at 0.25 s and 1.0 s. Saves weights/heads/<backbone>_onset.pt, loaded by
adapters/head_<backbone>_onset.py. Embeddings cached in diagnosis/onset_feats/.

  .venv/Scripts/python diagnosis/train_onset_head.py [clap_general|efficientat_mn10]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from adapters._common import CLASSES, WEIGHTS  # noqa: E402
from adapters.head import embedder  # noqa: E402
from train_head import head_model, top1_acc  # noqa: E402

backbone = sys.argv[1] if len(sys.argv) > 1 else "clap_general"
CROPS, dev = 3, "cuda"
CACHE = Path(__file__).resolve().parent / "onset_feats"


def clips(data_dir, lengths, rng):
    lab = pd.read_csv(Path(data_dir) / "labels.csv")
    for _, g in lab.groupby("scene", sort=True):
        x, sr = sf.read(str(Path(data_dir) / g["wav"].iloc[0]), dtype="float32", always_2d=True)
        y = np.zeros(len(CLASSES), np.float32)
        y[[CLASSES.index(c) for c in g["cls"]]] = 1
        for L in lengths(rng):
            a = max(0, int((g["onset"].min() - 0.05 + rng.uniform(-0.05, 0.05)) * sr))
            out = np.zeros((sr, x.shape[1]), np.float32)
            piece = x[a:a + int(L * sr)]
            out[:len(piece)] = piece
            yield out.mean(axis=1, keepdims=True), sr, y


def features(name, data_dir, lengths, seed):
    path = CACHE / f"{backbone}_{name}.npz"
    if path.exists():
        z = np.load(path)
        return z["x"], z["y"]
    emb, xs, ys = embedder(backbone, dev), [], []
    for k, (a, sr, y) in enumerate(clips(data_dir, lengths, np.random.default_rng(seed))):
        xs.append(emb(a, sr))
        ys.append(y)
        if (k + 1) % 3000 == 0:
            print(f"  {name}: {k + 1}", flush=True)
    CACHE.mkdir(exist_ok=True)
    np.savez(path, x=np.stack(xs), y=np.stack(ys))
    return np.stack(xs), np.stack(ys)


xtr, ytr = features("train_mixed", HERE / "data_train", lambda r: r.uniform(0.15, 1.0, CROPS), 0)
xv25, yv25 = features("val_0.25", HERE / "data_val", lambda r: [0.25], 1)
xv10, yv10 = features("val_1.0", HERE / "data_val", lambda r: [1.0], 1)
print(f"train {xtr.shape}, val {xv25.shape}")

torch.manual_seed(0)
net = head_model(xtr.shape[1]).to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
Xtr, Ytr = torch.tensor(xtr, device=dev), torch.tensor(ytr, device=dev)
V = [(torch.tensor(x, device=dev), torch.tensor(y, device=dev)) for x, y in ((xv25, yv25), (xv10, yv10))]
best, best_ep, best_state = -1.0, -1, None
for ep in range(60):
    net.train()
    perm = torch.randperm(len(Xtr), device=dev)
    for i in range(0, len(perm), 256):
        b = perm[i:i + 256]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xtr[b]), Ytr[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        a25, a10 = (top1_acc(net(x).cpu().numpy(), y.cpu().numpy()) for x, y in V)
    score = (a25 + a10) / 2  # select for short and full clips alike
    if score > best:
        best, best_ep, best_state = score, ep, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(f"epoch {ep}: val top-1 0.25 s {a25:.3f}, 1.0 s {a10:.3f}", flush=True)
out = WEIGHTS / "heads" / f"{backbone}_onset.pt"
torch.save(dict(state=best_state, dim=xtr.shape[1], classes=CLASSES, val_top1=best, epoch=best_ep), out)
print(f"best mean val top-1 {best:.3f} at epoch {best_ep} -> {out}")
