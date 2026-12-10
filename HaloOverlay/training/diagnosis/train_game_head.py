"""Head trained on the public scenes plus game-rendered clips collected from UE (diagnosis/surround71/collect_*).

Same recipe as train_head.py (frozen embedding, LayerNorm-MLP head, AdamW, sqrt pos_weight, epoch chosen on the
public data_val top-1). Game clips: collect_train clean45 clips, JIT chunks each (the aligned one plus jittered
starts, -0.25..+0.35 s like train_head.py). The game test clips (collect_test, other sound families) are scored
only once, at the end: 1 s from 50 ms before the start, and its first 0.25 s zero-padded.

  .venv/Scripts/python diagnosis/train_game_head.py <clap_general|efficientat_mn10> [--no-game]
Saves weights/heads/<backbone>_game.pt (or _public.pt with --no-game); adapters/head_<backbone>_game.py loads it.
"""
import argparse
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

ap = argparse.ArgumentParser()
ap.add_argument("backbone", choices=["clap_general", "efficientat_mn10"])
ap.add_argument("--no-game", action="store_true")
ap.add_argument("--jitters", type=int, default=10)
a = ap.parse_args()
dev = "cuda"
COLLECT = HERE / "diagnosis" / "surround71"
CACHE = HERE / "diagnosis" / "game_feats"
CACHE.mkdir(exist_ok=True)
emb = None


def onehot(c):
    y = np.zeros(len(CLASSES), np.float32)
    y[CLASSES.index(c)] = 1
    return y


def game_set(split, tag, offsets):
    """Embeddings of collect_<split> clean45 clips at each (start offset s, length s); cached."""
    global emb
    path = CACHE / f"{a.backbone}_{split}_{tag}.npz"
    if path.exists():
        z = np.load(path)
        return z["x"], z["y"], z["k"]
    emb = emb or embedder(a.backbone, dev)
    d = pd.read_csv(COLLECT / f"collect_{split}" / "labels.csv")
    d = d[d.clean45 | d.file.astype(str).str.startswith("halomix_")]
    xs, ys, ks = [], [], []
    for r in d.itertuples():
        x, sr = sf.read(str(COLLECT / f"collect_{split}" / "clips" / r.file), dtype="float32", always_2d=True)
        for k, (off, L) in enumerate(offsets(r)):
            a0 = int((0.25 + off) * sr)
            c = np.zeros((sr, 1), np.float32)
            piece = x[a0:a0 + int(L * sr)]
            c[:len(piece)] = piece
            xs.append(emb(c, sr))
            ys.append(onehot(r.cls))
            ks.append(k)
    np.savez(path, x=np.stack(xs), y=np.stack(ys), k=np.array(ks))
    return np.stack(xs), np.stack(ys), np.array(ks)


pub = np.load(HERE / "features" / f"{a.backbone}_data_train_j3.npz")
val = np.load(HERE / "features" / f"{a.backbone}_data_val_j1.npz")
xtr, ytr = pub["x"], pub["y"]
if not a.no_game:
    rng = np.random.default_rng(0)
    gx, gy, _ = game_set("train", f"j{a.jitters}", lambda r: [(0.0, 1.0)] + [(rng.uniform(-0.25, 0.35), 1.0) for _ in range(a.jitters - 1)])
    xtr, ytr = np.concatenate([xtr, gx]), np.concatenate([ytr, gy])
tx, ty, tk = game_set("test", "1s_025s", lambda r: [(0.0, 1.0), (0.0, 0.25)])
print(f"train {xtr.shape}, public val {val['x'].shape}, game test {int((tk == 0).sum())} clips")

torch.manual_seed(0)
net = head_model(xtr.shape[1]).to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
pos = torch.tensor(ytr.mean(0), device=dev)
lossf = torch.nn.BCEWithLogitsLoss(pos_weight=((1 - pos) / pos.clamp(min=1e-3)).sqrt())
Xtr, Ytr, Xva = (torch.tensor(v, device=dev) for v in (xtr, ytr, val["x"]))
best, best_state, best_ep = -1.0, None, -1
for ep in range(60):
    net.train()
    perm = torch.randperm(len(Xtr), device=dev)
    for i in range(0, len(perm), 256):
        b = perm[i:i + 256]
        opt.zero_grad()
        lossf(net(Xtr[b]), Ytr[b]).backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        acc = top1_acc(net(Xva).cpu().numpy(), val["y"])
    if acc > best:
        best, best_ep, best_state = acc, ep, {k: v.detach().clone() for k, v in net.state_dict().items()}
net.load_state_dict(best_state)
net.eval()
with torch.no_grad():
    lg = net(torch.tensor(tx, device=dev)).cpu().numpy()
pred = np.array(CLASSES)[lg.argmax(1)]
truth = np.array(CLASSES)[ty.argmax(1)]
tag = "public" if a.no_game else "game"
print(f"{a.backbone}_{tag}: epoch {best_ep}, public val top-1 {best:.3f}, game test top-1 1.0 s "
      f"{(pred == truth)[tk == 0].mean():.3f}, 0.25 s {(pred == truth)[tk == 1].mean():.3f}")
print("   per class 1.0 s:", {c: f"{int(((pred == truth) & (truth == c))[tk == 0].sum())}/{int((truth == c)[tk == 0].sum())}"
                             for c in sorted(set(truth))})
out = WEIGHTS / "heads" / f"{a.backbone}_{tag}.pt"
torch.save(dict(state=best_state, dim=xtr.shape[1], classes=CLASSES, val_top1=best, epoch=best_ep), out)
