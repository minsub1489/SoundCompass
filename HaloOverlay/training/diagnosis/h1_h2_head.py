"""H1/H2/H3: CLAP larger_general head diagnostics on cached embeddings (features/*.npz) plus test2 embeddings
computed here at 1/2/4 s chunks (cached in diagnosis/). Nothing outside diagnosis/ is written.

  .venv/Scripts/python diagnosis/h1_h2_head.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adapters._common import CLASSES, WEIGHTS  # noqa: E402
from train_head import head_model, top1_acc  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
C = len(CLASSES)
tr = np.load(HERE / "features/clap_general_data_train_j3.npz")
va = np.load(HERE / "features/clap_general_data_val_j1.npz")
xtr, ytr, xva, yva = tr["x"], tr["y"], va["x"], va["y"]
vlab = pd.read_csv(HERE / "data_val/labels.csv").groupby("scene", sort=True).first()
assert len(vlab) == len(xva)
v_single = (vlab.condition != "multi").values  # single + bg = one event
v_cls = vlab.cls.values

# ---- test2 embeddings at several chunk lengths (same cut as evaluate.py) ----
tlab_ev = pd.read_csv(HERE / "data_test2_binaural/labels.csv")
tlab = tlab_ev.groupby("scene", sort=True).first()
yte = np.zeros((len(tlab), C), np.float32)
for k, (_, g) in enumerate(tlab_ev.groupby("scene", sort=True)):
    yte[k, [CLASSES.index(c) for c in g.cls]] = 1
t_one = (tlab.condition != "multi").values
t_cls = tlab.cls.values
feats, emb = {}, None
for L in (1.0, 2.0, 4.0):
    cache = OUT / f"feat_test2_binaural_clap_general_{L:.0f}s.npz"
    if not cache.exists():
        if emb is None:
            from adapters.head import embedder
            emb = embedder("clap_general", dev)
        xs = []
        for r in tlab.itertuples():
            x, sr = sf.read(str(HERE / "data_test2_binaural" / r.wav), dtype="float32", always_2d=True)
            a = max(0, int((r.onset - 0.05) * sr))
            xs.append(emb(x[a:a + int(L * sr)], sr))
        np.savez(cache, x=np.stack(xs))
    feats[L] = np.load(cache)["x"]
xte = feats[1.0]


def logits(net, x):
    net.eval()
    with torch.no_grad():
        return net(torch.tensor(x, device=dev)).cpu().numpy()


def acc_one(lg, y, sel):
    return float(y[sel][np.arange(sel.sum()), lg[sel].argmax(1)].mean())


# ---- shipped checkpoint ----
ck = torch.load(WEIGHTS / "heads/clap_general.pt", map_location="cpu", weights_only=False)
ship = head_model(ck["dim"])
ship.load_state_dict(ck["state"])
ship.to(dev)
lv, lt = logits(ship, xva), logits(ship, xte)
t_single = (tlab.condition == "single").values
print(f"shipped head: saved val_top1={ck['val_top1']:.3f} epoch={ck['epoch']} | recomputed val top1={top1_acc(lv, yva):.3f}"
      f" val single+bg={acc_one(lv, yva, v_single):.3f} | test2 single+bg={acc_one(lt, yte, t_one):.3f}"
      f" test2 single={acc_one(lt, yte, t_single):.3f}")


# ---- H2: learning curves, MLP head (as shipped) vs linear head ----
def train(kind, epochs=60, seed=0):
    torch.manual_seed(seed)
    if kind == "mlp":
        net = head_model(xtr.shape[1])
    else:
        net = torch.nn.Sequential(torch.nn.LayerNorm(xtr.shape[1]), torch.nn.Linear(xtr.shape[1], C))
    net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    pos = torch.tensor(ytr.mean(0), device=dev)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=((1 - pos) / pos.clamp(min=1e-3)).sqrt())
    X, Y = torch.tensor(xtr, device=dev), torch.tensor(ytr, device=dev)
    curve = []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            lossf(net(X[b]), Y[b]).backward()
            opt.step()
        ltr, lva, lte = logits(net, xtr[::3]), logits(net, xva), logits(net, xte)
        curve.append(dict(kind=kind, epoch=ep, train_top1=top1_acc(ltr, ytr[::3]), val_top1=top1_acc(lva, yva),
                          val_single_bg=acc_one(lva, yva, v_single), test_single_bg=acc_one(lte, yte, t_one),
                          test_single=acc_one(lte, yte, t_single)))
    return net, pd.DataFrame(curve)


curves = []
for kind in ("mlp", "linear"):
    _, c = train(kind)
    curves.append(c)
    b = c.loc[c.val_top1.idxmax()]
    print(f"{kind:6s}: best val top1 {b.val_top1:.3f} @ep{int(b.epoch)} (train {b.train_top1:.3f}, test single {b.test_single:.3f}) |"
          f" last ep train {c.train_top1.iloc[-1]:.3f} val {c.val_top1.iloc[-1]:.3f} test single {c.test_single.iloc[-1]:.3f} |"
          f" best test single {c.test_single.max():.3f} @ep{int(c.test_single.idxmax())}")
pd.concat(curves).to_csv(OUT / "h2_curves.csv", index=False)
cv = pd.concat(curves)
print(cv[cv.epoch.isin([0, 3, 7, 15, 30, 59])].to_string(index=False, float_format="%.3f"))


# ---- H1: confusion matrices (rows = truth, single-event chunks) ----
def confusion(lg, cls_names):
    cm = pd.crosstab(pd.Series(cls_names, name="true"), pd.Series(np.array(CLASSES)[lg.argmax(1)], name="pred"))
    return cm.reindex(index=CLASSES, columns=CLASSES, fill_value=0)


def top_pairs(cm, n=12):
    r = cm / cm.sum(1).values[:, None]
    pairs = [(a, b, r.loc[a, b] + r.loc[b, a], int(cm.loc[a, b]), int(cm.loc[b, a]))
             for i, a in enumerate(CLASSES) for b in CLASSES[i + 1:]]
    return sorted(pairs, key=lambda p: -p[2])[:n]


cm_v = confusion(lv[v_single], v_cls[v_single])
cm_t = confusion(lt[t_one], t_cls[t_one])
cm_v.to_csv(OUT / "h1_confusion_val.csv")
cm_t.to_csv(OUT / "h1_confusion_test2.csv")
for name, cm in (("val", cm_v), ("test2", cm_t)):
    print(f"\n{name} per-class recall:", {c: round(cm.loc[c, c] / max(1, cm.loc[c].sum()), 2) for c in CLASSES})
    print(f"{name} most confused pairs (a, b, rate a->b + b->a, n a->b, n b->a):")
    for p in top_pairs(cm):
        print("  ", p[0], p[1], round(p[2], 2), p[3], p[4])
    print(f"{name} predicted-class share:", (cm.sum(0) / cm.values.sum()).round(3).to_dict())


# ---- H1: upper bound when classes are merged (predictions mapped through the same merge) ----
def merged_acc(lg, cls_names, groups):
    m = {c: c for c in CLASSES}
    for g in groups:
        for c in g:
            m[c] = "+".join(g)
    pred = np.array([m[c] for c in np.array(CLASSES)[lg.argmax(1)]])
    true = np.array([m[c] for c in cls_names])
    return float((pred == true).mean())


merges = {"none": [], "Impact+MetalHit": [["Impact", "MetalHit"]], "Impact+Door": [["Impact", "Door"]],
          "Impact+Door+MetalHit+Footstep": [["Impact", "Door", "MetalHit", "Footstep"]],
          "Explosion+Gunshot": [["Explosion", "Gunshot"]], "Reload+Item+MetalHit": [["Reload", "Item", "MetalHit"]],
          "Fire+Hiss+Vehicle": [["Fire", "Hiss", "Vehicle"]]}
merges["top4 test pairs"] = [[a, b] for a, b, *_ in top_pairs(cm_t, 4)]
print("\nmerged-class accuracy (single+bg chunks): val | test2")
for k, g in merges.items():
    print(f"  {k:32s} {merged_acc(lv[v_single], v_cls[v_single], g):.3f} | {merged_acc(lt[t_one], t_cls[t_one], g):.3f}  {g}")

# ---- H3: chunk length with the shipped head (trained on 1 s) ----
print("\nH3 chunk length, shipped head, test2 (multi = top1 is one of the true classes):")
rows = []
for L, x in feats.items():
    lg = logits(ship, x)
    d = tlab.assign(hit=yte[np.arange(len(yte)), lg.argmax(1)])
    one = d[d.condition != "multi"]
    rows.append(dict(chunk_s=L, single=d[d.condition == "single"].hit.mean(), bg=d[d.condition == "bg"].hit.mean(),
                     multi_top1_in_set=d[d.condition == "multi"].hit.mean(),
                     **{a: one[one.acoustics == a].hit.mean() for a in ("dry", "atten", "room", "occluded")}))
h3 = pd.DataFrame(rows)
print(h3.to_string(index=False, float_format="%.3f"))
h3.to_csv(OUT / "h3_chunk_length.csv", index=False)
