"""Latency vs accuracy: classification heads trained and tested per chunk length (0.25 / 0.5 / 1.0 s).
Chunks are cut like evaluate.py (50 ms before the first onset), one aligned chunk per scene for train/val/test2,
so the 1.0 s row is the same-recipe baseline (the shipped heads use 3 jittered chunks per training scene).
Embeddings are cached in diagnosis/latency_feats/; weights/heads is not touched.

  .venv/Scripts/python diagnosis/latency_chunk.py      -> diagnosis/latency_chunk.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adapters._common import CLASSES  # noqa: E402
from adapters.head import embedder  # noqa: E402
from train_head import head_model  # noqa: E402

dev = "cuda"
LENGTHS = (0.25, 0.5, 1.0)
SETS = {"train": HERE / "data_train", "val": HERE / "data_val", "test2": HERE / "data_test2_binaural"}
CACHE = OUT / "latency_feats"
CACHE.mkdir(exist_ok=True)


def scenes(d):
    lab = pd.read_csv(d / "labels.csv")
    for sid, g in lab.groupby("scene", sort=True):
        y = np.zeros(len(CLASSES), np.float32)
        y[[CLASSES.index(c) for c in g.cls]] = 1
        yield g.iloc[0], y


def features(backbone, emb, name, L):
    f = CACHE / f"{backbone}_{name}_{L:.2f}s.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return z["x"], z["y"], z["cond"], z["ms"]
    xs, ys, cond, ms = [], [], [], []
    for r, y in scenes(SETS[name]):
        x, sr = sf.read(str(SETS[name] / r.wav), dtype="float32", always_2d=True)
        a = max(0, int((r.onset - 0.05) * sr))
        torch.cuda.synchronize(); t = time.perf_counter()
        xs.append(emb(x[a:a + int(L * sr)], sr))
        torch.cuda.synchronize(); ms.append((time.perf_counter() - t) * 1000)
        ys.append(y); cond.append(r.condition)
    np.savez(f, x=np.stack(xs), y=np.stack(ys), cond=np.array(cond), ms=np.array(ms))
    return features(backbone, emb, name, L)


def logits(net, x):
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(x, device=dev)).cpu().numpy()


def top1_hit(lg, y):
    return y[np.arange(len(y)), lg.argmax(1)]


def train(xtr, ytr, xva, yva, epochs=60):
    torch.manual_seed(0)
    net = head_model(xtr.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    pos = torch.tensor(ytr.mean(0), device=dev)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=((1 - pos) / pos.clamp(min=1e-3)).sqrt())
    X, Y = torch.tensor(xtr, device=dev), torch.tensor(ytr, device=dev)
    best, state = -1, None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            opt.zero_grad(); lossf(net(X[b]), Y[b]).backward(); opt.step()
        acc = top1_hit(logits(net, xva), yva).mean()
        if acc > best:
            best, state = acc, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return net, best


rows = []
for backbone in ("efficientat_mn10", "clap_general"):
    emb = embedder(backbone, dev)
    for L in LENGTHS:
        (xtr, ytr, _, _), (xva, yva, _, _), (xte, yte, cte, ms) = (features(backbone, emb, n, L) for n in SETS)
        net, val = train(xtr, ytr, xva, yva)
        hit = top1_hit(logits(net, xte), yte)
        rows.append(dict(backbone=backbone, chunk_s=L, val_top1=val, test_single=hit[cte == "single"].mean(),
                         test_bg=hit[cte == "bg"].mean(), test_multi_top1_in_set=hit[cte == "multi"].mean(),
                         embed_ms_mean=np.mean(ms[3:]), embed_ms_p95=np.percentile(ms[3:], 95)))
        print(rows[-1], flush=True)
    del emb
    torch.cuda.empty_cache()
out = pd.DataFrame(rows)
out.to_csv(OUT / "latency_chunk.csv", index=False)
print(out.to_string(index=False, float_format="%.3f"))
