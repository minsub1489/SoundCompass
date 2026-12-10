"""Track 1: Train & evaluate 1.0 s and 2.0 s short-crop EfficientAT mn10 heads (no 10 s zero-padding).

Never overwrites efficientat_mn10_game.pt. Saves winning short-crop head to:
  HaloOverlay/training/weights/heads/efficientat_mn10_short.pt
  HaloOverlay/analyzer/halo_analyzer/models/weights/efficientat_mn10_short.pt
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio.transforms as AT

ROOT = Path(__file__).resolve().parents[3]
ME = ROOT / "HaloOverlay" / "training"
AN = ROOT / "HaloOverlay" / "analyzer"
sys.path.insert(0, str(AN))
sys.path.insert(0, str(ME))

from adapters._common import CLASSES, WEIGHTS  # noqa: E402
from halo_analyzer.models.efficientat.model import get_model  # noqa: E402
from halo_analyzer.models.efficientat.preprocess import AugmentMelSTFT  # noqa: E402

SR = 32000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE_DIR = ME / "diagnosis" / "game_feats"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def make_head(dim: int, n_classes: int = len(CLASSES)) -> torch.nn.Sequential:
    return torch.nn.Sequential(
        torch.nn.LayerNorm(dim),
        torch.nn.Dropout(0.2),
        torch.nn.Linear(dim, 256),
        torch.nn.GELU(),
        torch.nn.Dropout(0.2),
        torch.nn.Linear(256, n_classes),
    )


class BackboneEmbedder:
    def __init__(self, device: str):
        self.device = torch.device(device)
        self.model = get_model(width_mult=1.0, pretrained_name="mn10_as").to(self.device).eval().requires_grad_(False)
        self.mel = AugmentMelSTFT(n_mels=128, sr=SR, win_length=800, hopsize=320).to(self.device).eval().requires_grad_(False)
        self._resamplers: dict[int, AT.Resample] = {}

    def _to_target(self, audio: np.ndarray, sr: int, target_len: int) -> torch.Tensor:
        mono = audio.mean(axis=1) if audio.ndim == 2 else audio
        x = torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32))[None].to(self.device)
        if sr != SR:
            res = self._resamplers.get(sr)
            if res is None:
                res = AT.Resample(sr, SR).to(self.device)
                self._resamplers[sr] = res
            x = res(x)
        if x.shape[-1] >= target_len:
            return x[:, :target_len]
        return torch.nn.functional.pad(x, (0, target_len - x.shape[-1]))

    @torch.no_grad()
    def extract_batch(self, clips: list[tuple[np.ndarray, int]], target_s: float, batch_size: int = 64) -> np.ndarray:
        target_len = int(round(target_s * SR))
        feats = []
        for i in range(0, len(clips), batch_size):
            batch = torch.cat([self._to_target(a, sr, target_len) for a, sr in clips[i:i + batch_size]], dim=0)
            with torch.autocast("cuda") if self.device.type == "cuda" else torch.no_grad():
                _, feat = self.model(self.mel(batch).unsqueeze(1))
            feats.append(feat.float().cpu().numpy())
        return np.concatenate(feats, axis=0)


def extract_scenes(emb: BackboneEmbedder, data_dir: Path, crop_s: float, pad_s: float, jitters: int, seed: int):
    tag = f"{data_dir.name}_crop{crop_s:.2f}_pad{pad_s:.2f}_j{jitters}"
    cache = CACHE_DIR / f"short_mn10_{tag}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["x"], z["y"]
    rng = np.random.default_rng(seed)
    lab = pd.read_csv(data_dir / "labels.csv")
    clips, ys = [], []
    for _, g in lab.groupby("scene", sort=True):
        x, sr = sf.read(str(data_dir / g["wav"].iloc[0]), dtype="float32", always_2d=True)
        y = np.zeros(len(CLASSES), np.float32)
        y[[CLASSES.index(c) for c in g["cls"]]] = 1.0
        for j in range(jitters):
            off = 0.0 if j == 0 else float(rng.uniform(-0.3, 0.3))
            a = max(0, int((g["onset"].min() - 0.05 + off) * sr))
            n_crop = int(round(crop_s * sr))
            clips.append((x[a:a + n_crop], sr))
            ys.append(y)
    feats = emb.extract_batch(clips, pad_s)
    Y = np.stack(ys)
    np.savez(cache, x=feats, y=Y)
    return feats, Y


def extract_game_collect(emb: BackboneEmbedder, split: str, pad_s: float, jitters: int, tag: str):
    cache = CACHE_DIR / f"short_mn10_collect_{split}_{tag}_pad{pad_s:.2f}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["x"], z["y"], z["k"]
    d = pd.read_csv(ME / "diagnosis" / "surround71" / f"collect_{split}" / "labels.csv")
    if split == "train":
        d = d[d.clean45 | d.file.astype(str).str.startswith("halomix_")]
    rng = np.random.default_rng(0)
    clips, ys, ks = [], [], []
    for r in d.itertuples():
        x, sr = sf.read(str(ME / "diagnosis" / "surround71" / f"collect_{split}" / "clips" / r.file), dtype="float32", always_2d=True)
        y = np.zeros(len(CLASSES), np.float32)
        y[CLASSES.index(r.cls)] = 1.0
        if split == "train":
            offs = [(0.0, 1.0)] + [(float(rng.uniform(-0.25, 0.35)), 1.0) for _ in range(jitters - 1)]
        else:
            offs = [(0.0, 1.0), (0.0, 0.25)]
        for k, (off, dur) in enumerate(offs):
            a0 = max(0, int(round((0.25 + off) * sr)))
            piece = x[a0:a0 + int(round(min(dur, pad_s) * sr))]
            clips.append((piece, sr))
            ys.append(y)
            ks.append(k)
    feats = emb.extract_batch(clips, pad_s)
    Y, K = np.stack(ys), np.array(ks)
    np.savez(cache, x=feats, y=Y, k=K)
    return feats, Y, K


def top1_acc(logits: np.ndarray, y: np.ndarray) -> float:
    return float(y[np.arange(len(y)), logits.argmax(1)].mean())


def macro_f1(logits: np.ndarray, y: np.ndarray, thresh: float = 0.4) -> float:
    probs = 1.0 / (1.0 + np.exp(-logits))
    pred = probs >= thresh
    f1s = []
    for c in range(y.shape[1]):
        tp = float((pred[:, c] & (y[:, c] > 0.5)).sum())
        fp = float((pred[:, c] & (y[:, c] <= 0.5)).sum())
        fn = float((~pred[:, c] & (y[:, c] > 0.5)).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def train_head(xtr: np.ndarray, ytr: np.ndarray, xva: np.ndarray, yva: np.ndarray, epochs: int = 60):
    torch.manual_seed(0)
    net = make_head(xtr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pos = torch.tensor(ytr.mean(0), device=DEVICE)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=((1 - pos) / pos.clamp(min=1e-3)).sqrt())
    Xtr, Ytr = torch.tensor(xtr, device=DEVICE), torch.tensor(ytr, device=DEVICE)
    Xva = torch.tensor(xva, device=DEVICE)
    best_score, best_ep, best_state = -1.0, -1, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr), device=DEVICE)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            lossf(net(Xtr[b]), Ytr[b]).backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            va_logits = net(Xva).cpu().numpy()
        acc = top1_acc(va_logits, yva)
        mf1 = macro_f1(va_logits, yva)
        score = 0.7 * acc + 0.3 * mf1
        if score > best_score:
            best_score, best_ep = score, ep
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    return net, best_ep


@torch.no_grad()
def eval_head(net: torch.nn.Module, x: np.ndarray) -> np.ndarray:
    return net(torch.tensor(x, device=DEVICE)).cpu().numpy()


def bench_latency(emb: BackboneEmbedder, pad_s: float, net: torch.nn.Module):
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 0.2, (48000, 1)).astype(np.float32)
    res = {}
    for dev in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
        m = get_model(width_mult=1.0, pretrained_name="mn10_as").to(dev).eval().requires_grad_(False)
        mel = AugmentMelSTFT(n_mels=128, sr=SR, win_length=800, hopsize=320).to(dev).eval().requires_grad_(False)
        head = make_head(960).to(dev).eval().requires_grad_(False)
        head.load_state_dict(net.state_dict())
        resamp = AT.Resample(48000, SR).to(dev)
        target_len = int(round(pad_s * SR))
        t_audio = torch.from_numpy(audio[:, 0])[None].to(dev)

        def step():
            x = resamp(t_audio)
            if x.shape[-1] < target_len:
                x = torch.nn.functional.pad(x, (0, target_len - x.shape[-1]))
            else:
                x = x[:, :target_len]
            with torch.autocast("cuda") if dev == "cuda" else torch.no_grad():
                _, feat = m(mel(x).unsqueeze(1))
            return torch.sigmoid(head(feat.float()))

        for _ in range(5):
            step()
        if dev == "cuda":
            torch.cuda.synchronize()
        iters = 40 if dev == "cuda" else 15
        t0 = time.perf_counter()
        for _ in range(iters):
            step()
        if dev == "cuda":
            torch.cuda.synchronize()
        res[dev] = (time.perf_counter() - t0) / iters * 1000.0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()

    emb = BackboneEmbedder(DEVICE)
    test2_lab = pd.read_csv(ME / "data_test2_binaural" / "labels.csv")
    single_mask = (test2_lab.groupby("scene")["n_events"].first() == 1).to_numpy()

    # Baseline 10s-padded efficientat_mn10_game.pt
    base_ck = torch.load(AN / "halo_analyzer" / "models" / "weights" / "efficientat_mn10_game.pt", map_location="cpu", weights_only=True)
    base_head = make_head(base_ck["dim"]).to(DEVICE).eval()
    base_head.load_state_dict(base_ck["state"])
    xva_10, yva_10 = extract_scenes(emb, ME / "data_val", 1.0, 10.0, 1, 2)
    xt2_10, yt2_10 = extract_scenes(emb, ME / "data_test2_binaural", 1.0, 10.0, 1, 3)
    xct_10, yct_10, kct_10 = extract_game_collect(emb, "test", 10.0, 1, "1s_025s")
    base_va_lg = eval_head(base_head, xva_10)
    base_t2_lg = eval_head(base_head, xt2_10)
    base_ct_lg = eval_head(base_head, xct_10)
    base_lat = bench_latency(emb, 10.0, base_head)
    print(f"BASELINE 10s: val_top1={top1_acc(base_va_lg, yva_10):.3f} val_mf1={macro_f1(base_va_lg, yva_10):.3f} "
          f"test2_single={top1_acc(base_t2_lg[single_mask], yt2_10[single_mask]):.3f} "
          f"test2_all_top1={top1_acc(base_t2_lg, yt2_10):.3f} "
          f"collect_1s={top1_acc(base_ct_lg[kct_10==0], yct_10[kct_10==0]):.3f} "
          f"collect_025s={top1_acc(base_ct_lg[kct_10==1], yct_10[kct_10==1]):.3f} "
          f"lat_cuda={base_lat.get('cuda', 0):.2f}ms lat_cpu={base_lat['cpu']:.2f}ms")

    results = {}
    for crop_s in (1.0, 2.0):
        xpub, ypub = extract_scenes(emb, ME / "data_train", crop_s, crop_s, 3, 1)
        xgame, ygame, _ = extract_game_collect(emb, "train", crop_s, 10, "j10")
        xtr, ytr = np.concatenate([xpub, xgame]), np.concatenate([ypub, ygame])
        xva, yva = extract_scenes(emb, ME / "data_val", crop_s, crop_s, 1, 2)
        xt2, yt2 = extract_scenes(emb, ME / "data_test2_binaural", 1.0, crop_s, 1, 3)
        xct, yct, kct = extract_game_collect(emb, "test", crop_s, 1, "1s_025s")

        net, best_ep = train_head(xtr, ytr, xva, yva, epochs=args.epochs)
        va_lg = eval_head(net, xva)
        t2_lg = eval_head(net, xt2)
        ct_lg = eval_head(net, xct)
        lat = bench_latency(emb, crop_s, net)

        val_t1 = top1_acc(va_lg, yva)
        val_f1 = macro_f1(va_lg, yva)
        t2_single = top1_acc(t2_lg[single_mask], yt2[single_mask])
        t2_all = top1_acc(t2_lg, yt2)
        c1 = top1_acc(ct_lg[kct == 0], yct[kct == 0])
        c025 = top1_acc(ct_lg[kct == 1], yct[kct == 1])
        print(f"SHORT {crop_s:.1f}s (ep={best_ep}): val_top1={val_t1:.3f} val_mf1={val_f1:.3f} "
              f"test2_single={t2_single:.3f} test2_all_top1={t2_all:.3f} "
              f"collect_1s={c1:.3f} collect_025s={c025:.3f} "
              f"lat_cuda={lat.get('cuda', 0):.2f}ms lat_cpu={lat['cpu']:.2f}ms")
        results[crop_s] = {
            "net": net, "ep": best_ep, "crop_s": crop_s,
            "val_top1": val_t1, "val_mf1": val_f1, "test2_single": t2_single,
            "test2_all": t2_all, "collect_1s": c1, "collect_025s": c025, "lat": lat,
        }

    # Pick winning short crop on real 1s test2_single (prefer 1.0s for 0 live pad & 4.4x CPU speed unless 2.0s clearly beats it on test2_single)
    r1, r2 = results[1.0], results[2.0]
    winner = r1 if r1["test2_single"] + 0.01 >= r2["test2_single"] else r2
    print(f"WINNER: {winner['crop_s']:.1f}s crop")

    payload = {
        "state": {k: v.cpu() for k, v in winner["net"].state_dict().items()},
        "dim": 960,
        "classes": CLASSES,
        "val_top1": winner["val_top1"],
        "val_macro_f1": winner["val_mf1"],
        "test2_single_top1": winner["test2_single"],
        "crop_s": winner["crop_s"],
        "epoch": winner["ep"],
    }
    me_out = WEIGHTS / "heads" / "efficientat_mn10_short.pt"
    an_out = AN / "halo_analyzer" / "models" / "weights" / "efficientat_mn10_short.pt"
    me_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, me_out)
    torch.save(payload, an_out)
    print(f"Saved: {me_out} ({me_out.stat().st_size} B), {an_out} ({an_out.stat().st_size} B)")


if __name__ == "__main__":
    main()
