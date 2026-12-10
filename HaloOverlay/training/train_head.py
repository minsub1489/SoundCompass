"""Train a small classification head on a frozen audio embedding, using the rendered training scenes.

  .venv/Scripts/python train_head.py efficientat_mn10 [--train data_train --val data_val]
  .venv/Scripts/python train_head.py clap_general

Each scene gives 1 s chunks cut like evaluate.py does (50 ms before the first onset), plus jittered copies for
training. Targets are multi-hot over the 16 classes (adapters/_common.CLASSES) (every event of the scene starts inside the chunk). The head
(embedding -> 256 -> 16, BCE) is selected on the validation scenes and saved to weights/heads/<backbone>.pt;
adapters/head_<backbone>.py loads it for evaluation. Embeddings are cached in features/.
"""
import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adapters._common import CLASSES  # noqa: E402
from adapters.head import embedder  # noqa: E402


def chunks(data_dir, jitters, seed):
    """Yield (audio chunk, sr, multi-hot target) per scene and jitter (seconds added to the chunk start)."""
    rng = np.random.default_rng(seed)
    lab = pd.read_csv(Path(data_dir) / "labels.csv")
    for _, g in lab.groupby("scene", sort=True):
        x, sr = sf.read(str(Path(data_dir) / g["wav"].iloc[0]), dtype="float32", always_2d=True)
        y = np.zeros(len(CLASSES), np.float32)
        y[[CLASSES.index(c) for c in g["cls"]]] = 1
        for j in range(jitters):
            off = 0.0 if j == 0 else float(rng.uniform(-0.3, 0.3))
            a = max(0, int((g["onset"].min() - 0.05 + off) * sr))
            yield x[a:a + sr], sr, y


def embed_set(name, emb, data_dir, jitters, seed):
    cache = HERE / "features" / f"{name}_{Path(data_dir).name}_j{jitters}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["x"], z["y"]
    xs, ys = [], []
    for k, (a, sr, y) in enumerate(chunks(data_dir, jitters, seed)):
        xs.append(emb(a, sr))
        ys.append(y)
        if (k + 1) % 2000 == 0:
            print(f"  {Path(data_dir).name}: {k + 1} chunks", flush=True)
    cache.parent.mkdir(exist_ok=True)
    np.savez(cache, x=np.stack(xs), y=np.stack(ys))
    return np.stack(xs), np.stack(ys)


def head_model(dim):
    return torch.nn.Sequential(torch.nn.LayerNorm(dim), torch.nn.Dropout(0.2), torch.nn.Linear(dim, 256),
                               torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, len(CLASSES)))


def top1_acc(logits, y):
    """Share of chunks whose top class is one of the true classes (single-event chunks: plain accuracy)."""
    return float(y[np.arange(len(y)), logits.argmax(1)].mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("backbone", choices=["efficientat_mn10", "clap_general"])
    ap.add_argument("--train", default=str(HERE / "data_train"))
    ap.add_argument("--val", default=str(HERE / "data_val"))
    ap.add_argument("--jitters", type=int, default=3, help="chunks per training scene (1 aligned + jittered)")
    ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    emb = embedder(a.backbone, dev)
    xtr, ytr = embed_set(a.backbone, emb, a.train, a.jitters, 1)
    xva, yva = embed_set(a.backbone, emb, a.val, 1, 2)
    print(f"train {xtr.shape}, val {xva.shape}")
    torch.manual_seed(0)
    net = head_model(xtr.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    pos = torch.tensor(ytr.mean(0), device=dev)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=((1 - pos) / pos.clamp(min=1e-3)).sqrt())  # soften class imbalance
    Xtr, Ytr = torch.tensor(xtr, device=dev), torch.tensor(ytr, device=dev)
    Xva = torch.tensor(xva, device=dev)
    best, best_state = -1.0, None
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            lossf(net(Xtr[b]), Ytr[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            acc = top1_acc(net(Xva).cpu().numpy(), yva)
        if acc > best:
            best, best_state, best_ep = acc, {k: v.detach().clone() for k, v in net.state_dict().items()}, ep
    out = HERE / "weights" / "heads" / f"{a.backbone}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=best_state, dim=xtr.shape[1], classes=CLASSES, val_top1=best, epoch=best_ep), out)
    print(f"best val top-1 {best:.3f} at epoch {best_ep} -> {out}")


if __name__ == "__main__":
    main()
