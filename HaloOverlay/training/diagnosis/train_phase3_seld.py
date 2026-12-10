"""Track 3: Fine-tune DCASE 2025 stereo SELD baseline (SELDModel) on 6,000 game stereo scenes.

Saves checkpoint (< 10 MB) to:
  HaloOverlay/training/weights/dcase2025_seld_game.pt
Evaluates on data_test2_binaural, data_test2_pan, and data_test2_sadie (single & multi) vs gcc_phat & pretrained dcase2025_seld.
"""
import itertools
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF
import torchaudio.transforms as AT

ROOT = Path(__file__).resolve().parents[3]
ME = ROOT / "HaloOverlay" / "training"
AN = ROOT / "HaloOverlay" / "analyzer"
sys.path.insert(0, str(AN))
sys.path.insert(0, str(ME))

from adapters._common import CLASSES, REPOS, WEIGHTS  # noqa: E402
from evaluate import ang_err, as_list, fold_front, match  # noqa: E402

CKPT_DIR = REPOS / "DCASE2025_seld_baseline/checkpoints/SELDnet_audio_multiACCDOA_20250331_152343"
CACHE_DIR = ME / "diagnosis" / "game_feats"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SR = 24000
TRACKS = 3
N_CLASSES = len(CLASSES)
PERMS = list(itertools.permutations(range(TRACKS)))


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, pool_size=(5, 4), dropout=0.05):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(pool_size)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)))
        x = self.pool(x)
        return self.dropout(x)


class SELDNetGame(nn.Module):
    def __init__(self, params: dict, n_classes: int = N_CLASSES):
        super().__init__()
        self.params = dict(params)
        self.n_classes = n_classes
        self.conv_blocks = nn.ModuleList()
        for conv_cnt in range(params["nb_conv_blocks"]):
            self.conv_blocks.append(
                ConvBlock(
                    in_channels=params["nb_conv_filters"] if conv_cnt else 2,
                    out_channels=params["nb_conv_filters"],
                    pool_size=(params["t_pool_size"][conv_cnt], params["f_pool_size"][conv_cnt]),
                    dropout=params["dropout"],
                )
            )
        self.gru_input_dim = params["nb_conv_filters"] * int(np.floor(params["nb_mels"] / np.prod(params["f_pool_size"])))
        self.gru = nn.GRU(
            input_size=self.gru_input_dim,
            hidden_size=params["rnn_size"],
            num_layers=params["nb_rnn_layers"],
            batch_first=True,
            dropout=params["dropout"],
            bidirectional=True,
        )
        self.mhsa_layers = nn.ModuleList([
            nn.MultiheadAttention(embed_dim=params["rnn_size"], num_heads=params["nb_attn_heads"],
                                  dropout=params["dropout"], batch_first=True)
            for _ in range(params["nb_self_attn_layers"])
        ])
        self.layer_norms = nn.ModuleList([nn.LayerNorm(params["rnn_size"]) for _ in range(params["nb_self_attn_layers"])])
        self.fnn_list = nn.ModuleList()
        for fc_cnt in range(params["nb_fnn_layers"]):
            self.fnn_list.append(nn.Linear(params["fnn_size"] if fc_cnt else params["rnn_size"], params["fnn_size"], bias=True))
        self.output_dim = TRACKS * 3 * n_classes
        self.fnn_list.append(nn.Linear(params["fnn_size"] if params["nb_fnn_layers"] else params["rnn_size"], self.output_dim, bias=True))
        self.doa_act = nn.Tanh()
        self.dist_act = nn.ReLU()

    def forward(self, audio_feat: torch.Tensor) -> torch.Tensor:
        x = audio_feat
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        x = x.transpose(1, 2).contiguous()
        x = x.view(x.shape[0], x.shape[1], -1).contiguous()
        x, _ = self.gru(x)
        x = torch.tanh(x)
        x = x[:, :, x.shape[-1] // 2:] * x[:, :, :x.shape[-1] // 2]
        for mhsa, ln in zip(self.mhsa_layers, self.layer_norms):
            xin = x
            x, _ = mhsa(xin, xin, xin)
            x = ln(x + xin)
        for fc in self.fnn_list[:-1]:
            x = fc(x)
        pred = self.fnn_list[-1](x)
        pred = pred.reshape(pred.size(0), pred.size(1), TRACKS, 3, self.n_classes)
        doa_pred = self.doa_act(pred[:, :, :, 0:2, :])
        dist_pred = self.dist_act(pred[:, :, :, 2:3, :])
        return torch.cat((doa_pred, dist_pred), dim=3)  # (B, T, 3, 3, n_classes)


def extract_features_for_split(data_dir: Path, device: str):
    cache = CACHE_DIR / f"seld_24k_{data_dir.name}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["feat"], z["doa"], z["dist"], z["mask"], z["non_dry"]

    lab = pd.read_csv(data_dir / "labels.csv")
    resampler = AT.Resample(48000, SR).to(device)
    window = torch.hann_window(960, periodic=True, device=device)
    melW = AF.melscale_fbanks(
        n_freqs=513, f_min=0.0, f_max=SR / 2.0, n_mels=64,
        sample_rate=SR, norm="slaney", mel_scale="slaney"
    ).T.to(device=device, dtype=torch.float32)

    feats, doas, dists, masks, non_drys = [], [], [], [], []
    for _, g in lab.groupby("scene", sort=True):
        x, sr = sf.read(str(data_dir / g["wav"].iloc[0]), dtype="float32", always_2d=True)
        a = max(0, int((float(g["onset"].min()) - 0.05) * sr))
        chunk = x[a:a + sr]
        if len(chunk) < sr:
            chunk = np.pad(chunk, ((0, sr - len(chunk)), (0, 0)))
        xt = torch.from_numpy(chunk.T.copy()).to(device)
        if sr != SR:
            xt = resampler(xt) if sr == 48000 else AT.Resample(sr, SR).to(device)(xt)
        xt = xt[:, :SR]
        spec = torch.stft(xt, n_fft=1024, hop_length=480, win_length=960, window=window,
                          center=True, pad_mode="constant", return_complex=True)
        power = spec.real ** 2 + spec.imag ** 2
        mel = torch.matmul(melW, power)
        db = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
        db = torch.maximum(db, db.max() - 80.0)
        feats.append(db.transpose(1, 2).cpu().numpy().astype(np.float16))  # (2, 51, 64)

        ev_doa = np.zeros((TRACKS, 2, N_CLASSES), dtype=np.float32)
        ev_dist = np.zeros((TRACKS, N_CLASSES), dtype=np.float32)
        ev_mask = np.zeros((TRACKS, N_CLASSES), dtype=np.float32)
        for ti, row in enumerate(g.itertuples()):
            if ti >= TRACKS:
                break
            c = CLASSES.index(row.cls)
            faz = float(fold_front(row.azimuth))
            rad = np.radians(faz)
            ev_doa[ti, 0, c] = np.cos(rad)
            ev_doa[ti, 1, c] = np.sin(rad)
            ev_dist[ti, c] = float(row.distance)
            ev_mask[ti, c] = 1.0
        doas.append(ev_doa)
        dists.append(ev_dist)
        masks.append(ev_mask)
        non_drys.append(1.0 if g["acoustics"].iloc[0] != "dry" else 0.0)

    out = {
        "feat": np.stack(feats),
        "doa": np.stack(doas),
        "dist": np.stack(dists),
        "mask": np.stack(masks),
        "non_dry": np.array(non_drys, dtype=np.float32),
    }
    np.savez(cache, **out)
    return out["feat"], out["doa"], out["dist"], out["mask"], out["non_dry"]


def pit_loss(pred: torch.Tensor, tgt_doa: torch.Tensor, tgt_dist: torch.Tensor,
             tgt_mask: torch.Tensor, non_dry: torch.Tensor) -> torch.Tensor:
    """pred: (B, T, 3, 3, C). Pool over T via mean, exact 6-permutation PIT over 3 tracks."""
    p_mean = pred.mean(dim=1)  # (B, 3, 3, C)
    p_doa = p_mean[:, :, 0:2, :]  # (B, 3, 2, C)
    p_dist = p_mean[:, :, 2, :]   # (B, 3, C)

    perm_losses = []
    for perm in PERMS:
        idx = list(perm)
        td = tgt_doa[:, idx]      # (B, 3, 2, C)
        tm = tgt_mask[:, idx]     # (B, 3, C)
        w = 1.0 + 19.0 * tm.unsqueeze(2)  # (B, 3, 1, C)
        l_doa = (w * (p_doa - td) ** 2).mean(dim=(1, 2, 3))
        perm_losses.append(l_doa)
    stacked = torch.stack(perm_losses, dim=1)  # (B, 6)
    best_doa, best_p = stacked.min(dim=1)

    # Distance loss on best permutation for non-dry active slots
    perm_tensor = torch.tensor(PERMS, device=pred.device)[best_p]  # (B, 3)
    perm_idx = perm_tensor.unsqueeze(-1).expand(-1, -1, N_CLASSES)
    aligned_dist = torch.gather(tgt_dist, 1, perm_idx)
    aligned_mask = torch.gather(tgt_mask, 1, perm_idx) * non_dry.view(-1, 1, 1)
    denom = aligned_mask.sum().clamp(min=1.0)
    l_dist = (F.smooth_l1_loss(p_dist, aligned_dist, reduction="none") * aligned_mask).sum() / denom
    return best_doa.mean() + 0.03 * l_dist


def decode_predictions(out: np.ndarray, act_thresh: float = 0.35) -> list[dict]:
    """out: (T, 3, 3, C) -> list of dicts matching analyzer/evaluate adapter contract."""
    act = np.hypot(out[:, :, 0, :], out[:, :, 1, :])  # (T, 3, C)
    mean_act = act.mean(axis=0)
    picks = [tuple(i) for i in np.argwhere(mean_act > act_thresh)]
    if not picks:
        picks = [np.unravel_index(int(np.argmax(mean_act)), mean_act.shape)]
    picks = sorted(picks, key=lambda tc: -mean_act[tc])[:3]
    preds = []
    for t, c in picks:
        w = act[:, t, c]
        x = float((out[:, t, 0, c] * w).sum())
        y = float((out[:, t, 1, c] * w).sum())
        d = float(max(0.0, (out[:, t, 2, c] * w).sum() / max(float(w.sum()), 1e-9)))
        az = float(np.degrees(np.arctan2(y, x)))
        preds.append({"class": CLASSES[int(c)], "azimuth": az, "distance": d, "conf": float(mean_act[t, c])})
    return preds


@torch.no_grad()
def evaluate_seld_on_split(model: SELDNetGame, data_dir: Path, feats: np.ndarray, act_thresh: float = 0.35) -> dict:
    lab = pd.read_csv(data_dir / "labels.csv")
    scenes = list(lab.groupby("scene", sort=True))
    model.eval()
    X = torch.tensor(feats, dtype=torch.float32, device=DEVICE)
    outs = []
    for i in range(0, len(X), 128):
        outs.append(model(X[i:i + 128]).cpu().numpy())
    all_out = np.concatenate(outs, axis=0)

    single_az_errs, multi_az_errs, dist_errs = [], [], []
    multi_hits, multi_total, single_cls_hits, single_total = 0, 0, 0, 0
    for (_, g), out in zip(scenes, all_out):
        preds = as_list(decode_predictions(out, act_thresh=act_thresh))
        gts = [{"cls": r.cls, "azimuth": float(r.azimuth), "distance": float(r.distance)} for r in g.itertuples()]
        assign = match(preds, gts)
        is_multi = len(gts) > 1
        non_dry = g["acoustics"].iloc[0] != "dry"
        for gi, gt in enumerate(gts):
            pi = assign[gi]
            if is_multi:
                multi_total += 1
            else:
                single_total += 1
            if pi is not None:
                p = preds[pi]
                if is_multi:
                    multi_hits += 1
                elif p["class"] == gt["cls"]:
                    single_cls_hits += 1
                err_f = float(ang_err(fold_front(p["azimuth"]), fold_front(gt["azimuth"])))
                (multi_az_errs if is_multi else single_az_errs).append(err_f)
                if non_dry and p["distance"] is not None:
                    dist_errs.append(abs(p["distance"] - gt["distance"]))
    return {
        "single_az_mae": float(np.mean(single_az_errs)),
        "multi_az_mae": float(np.mean(multi_az_errs)),
        "dist_mae": float(np.mean(dist_errs)) if dist_errs else float("nan"),
        "multi_recall": multi_hits / multi_total if multi_total else float("nan"),
        "single_class_acc": single_cls_hits / single_total if single_total else float("nan"),
    }


def bench_seld(model: SELDNetGame, params: dict) -> dict:
    rng = np.random.default_rng(0)
    audio = rng.normal(0, 0.2, (48000, 2)).astype(np.float32)
    out = {}
    for dev in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
        m = SELDNetGame(params).to(dev).eval().requires_grad_(False)
        m.load_state_dict(model.state_dict())
        resamp = AT.Resample(48000, SR).to(dev)
        win = torch.hann_window(960, periodic=True, device=dev)
        melW = AF.melscale_fbanks(
            n_freqs=513, f_min=0.0, f_max=SR / 2.0, n_mels=64,
            sample_rate=SR, norm="slaney", mel_scale="slaney"
        ).T.to(device=dev, dtype=torch.float32)
        xt = torch.from_numpy(audio.T.copy()).to(dev)

        def step():
            y = resamp(xt)
            sp = torch.stft(y, n_fft=1024, hop_length=480, win_length=960, window=win,
                            center=True, pad_mode="constant", return_complex=True)
            mel = torch.matmul(melW, sp.real ** 2 + sp.imag ** 2)
            db = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
            db = torch.maximum(db, db.max() - 80.0)
            return m(db.transpose(1, 2)[None])

        for _ in range(5):
            step()
        if dev == "cuda":
            torch.cuda.synchronize()
        iters = 50 if dev == "cuda" else 20
        t0 = time.perf_counter()
        for _ in range(iters):
            step()
        if dev == "cuda":
            torch.cuda.synchronize()
        out[dev] = (time.perf_counter() - t0) / iters * 1000.0
    return out


def main():
    params = pickle.load(open(CKPT_DIR / "config.pkl", "rb"))
    ckpt = torch.load(CKPT_DIR / "best_model.pth", map_location="cpu", weights_only=False)["seld_model"]

    f_tr, d_tr, r_tr, m_tr, nd_tr = extract_features_for_split(ME / "data_train", DEVICE)
    f_va, d_va, r_va, m_va, nd_va = extract_features_for_split(ME / "data_val", DEVICE)
    f_b, _, _, _, _ = extract_features_for_split(ME / "data_test2_binaural", DEVICE)
    f_p, _, _, _, _ = extract_features_for_split(ME / "data_test2_pan", DEVICE)
    f_s, _, _, _, _ = extract_features_for_split(ME / "data_test2_sadie", DEVICE)

    torch.manual_seed(0)
    model = SELDNetGame(params).to(DEVICE)
    # Load all compatible pretrained backbone weights (everything except final 13-class linear layer)
    filtered = {k: v for k, v in ckpt.items() if not k.startswith("fnn_list.1.")}
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(f"Loaded pretrained SELD weights (missing={missing}, unexpected={unexpected})", flush=True)

    # Keep all 6000 training spectrograms in GPU memory (~156 MB)
    X_tr = torch.tensor(f_tr, dtype=torch.float32, device=DEVICE)
    D_tr = torch.tensor(d_tr, dtype=torch.float32, device=DEVICE)
    R_tr = torch.tensor(r_tr, dtype=torch.float32, device=DEVICE)
    M_tr = torch.tensor(m_tr, dtype=torch.float32, device=DEVICE)
    ND_tr = torch.tensor(nd_tr, dtype=torch.float32, device=DEVICE)

    X_va = torch.tensor(f_va, dtype=torch.float32, device=DEVICE)
    D_va = torch.tensor(d_va, dtype=torch.float32, device=DEVICE)
    R_va = torch.tensor(r_va, dtype=torch.float32, device=DEVICE)
    M_va = torch.tensor(m_va, dtype=torch.float32, device=DEVICE)
    ND_va = torch.tensor(nd_va, dtype=torch.float32, device=DEVICE)

    epochs = 25
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))

    best_val, best_ep, best_state = float("inf"), -1, None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr), device=DEVICE)
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            xb = X_tr[b]
            db = D_tr[b]
            # Random L<->R channel flip augmentation (flips azimuth sign -> negates y = sin(az))
            flip = (torch.rand(len(b), device=DEVICE) < 0.5)
            if flip.any():
                xb = xb.clone()
                xb[flip] = xb[flip][:, [1, 0]]
                db = db.clone()
                db[flip, :, 1, :] = -db[flip, :, 1, :]
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                out = model(xb)
                loss = pit_loss(out, db, R_tr[b], M_tr[b], ND_tr[b])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_losses = []
            for i in range(0, len(X_va), 128):
                va_losses.append(float(pit_loss(model(X_va[i:i + 128]), D_va[i:i + 128], R_va[i:i + 128], M_va[i:i + 128], ND_va[i:i + 128])))
            va_loss = float(np.mean(va_losses))
        if va_loss < best_val:
            best_val, best_ep = va_loss, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            print(f"epoch {ep+1:2d}/{epochs}: val_loss={va_loss:.4f} (best={best_val:.4f} @ {best_ep+1})", flush=True)

    model.load_state_dict(best_state)
    model.eval()
    for name, ddir, feat in (
        ("data_test2_binaural", ME / "data_test2_binaural", f_b),
        ("data_test2_pan", ME / "data_test2_pan", f_p),
        ("data_test2_sadie", ME / "data_test2_sadie", f_s),
    ):
        res = evaluate_seld_on_split(model, ddir, feat)
        print(f"EVAL {name}: {res}", flush=True)

    lat = bench_seld(model, params)
    print(f"LATENCY: cuda={lat.get('cuda', 0):.2f}ms cpu={lat['cpu']:.2f}ms", flush=True)

    out_me = WEIGHTS / "dcase2025_seld_game.pt"
    out_me.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state": best_state,
        "params": params,
        "classes": CLASSES,
        "epoch": best_ep,
        "val_loss": best_val,
    }
    torch.save(payload, out_me)
    print(f"Saved: {out_me} ({out_me.stat().st_size} B)", flush=True)
    if out_me.stat().st_size < 15 * 1024 * 1024:
        out_an = AN / "halo_analyzer" / "models" / "weights" / "dcase2025_seld_game.pt"
        torch.save(payload, out_an)
        print(f"Copied compact SELD ckpt -> {out_an} ({out_an.stat().st_size} B)", flush=True)


if __name__ == "__main__":
    main()
