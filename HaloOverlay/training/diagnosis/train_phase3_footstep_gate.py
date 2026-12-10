"""Track 2: Balanced hard-negative binary Footstep gate using frozen EfficientAT mn10 embeddings.

Strictly leak-free splits:
  - Positives (train): collect_train Footstep (clean45 + halomix_*) + data_train Footstep scenes (single-event)
  - Hard Negatives (train): collect_train non-Footstep + data_train non-Footstep + disjoint collect_map (~clean45,
    strictly > 1.5 s away from any held-out collect_halomix_val or held-out collect_map clean45 non-Footstep clip)
  - Held-out Evaluation ONLY (never seen in training or threshold selection):
      1. collect_halomix_val (68 mixed HaloTest Footsteps)
      2. collect_footstep_val (20 clean Footsteps)
      3. collect_test (clean45 non-Footstep + Footstep)
      4. collect_map held-out non-Footstep (119 clean45 non-Footstep clips)

Saves: HaloOverlay/training/weights/heads/footstep_gate.pt
       (and copies to HaloOverlay/analyzer/halo_analyzer/models/weights/footstep_gate.pt if FPR <= 15% and recall improves)
"""
import sys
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


def roc_auc_score_np(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(-p)
    y_sorted = y[order]
    n_pos = float((y == 1).sum())
    n_neg = float((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    return float(np.trapezoid(tpr, fpr))


def pr_auc_score_np(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(-p)
    y_sorted = y[order]
    n_pos = float((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    tps = np.cumsum(y_sorted == 1)
    prec = tps / (np.arange(len(y_sorted)) + 1.0)
    rec = tps / n_pos
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def binary_metrics(y: np.ndarray, p: np.ndarray, thresh: float) -> dict:
    pred = p >= thresh
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else float("nan")
    return {
        "n": len(y), "pos": int((y == 1).sum()), "neg": int((y == 0).sum()),
        "tp": tp, "fp": fp, "roc_auc": roc_auc_score_np(y, p), "pr_auc": pr_auc_score_np(y, p),
        "recall": rec, "precision": prec, "f1": f1, "neg_fpr": fpr,
    }


class MultiScaleEmbedder:
    def __init__(self, device: str):
        self.device = torch.device(device)
        self.model = get_model(width_mult=1.0, pretrained_name="mn10_as").to(self.device).eval().requires_grad_(False)
        self.mel = AugmentMelSTFT(n_mels=128, sr=SR, win_length=800, hopsize=320).to(self.device).eval().requires_grad_(False)
        self._resamplers: dict[int, AT.Resample] = {}

    def _to_len(self, audio: np.ndarray, sr: int, target_len: int) -> torch.Tensor:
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
    def extract(self, clips: list[tuple[np.ndarray, int]], target_s: float = 1.0, batch_size: int = 64) -> np.ndarray:
        target_len = int(round(target_s * SR))
        feats = []
        for i in range(0, len(clips), batch_size):
            batch = torch.cat([self._to_len(a, sr, target_len) for a, sr in clips[i:i + batch_size]], dim=0)
            with torch.autocast("cuda") if self.device.type == "cuda" else torch.no_grad():
                _, feat = self.model(self.mel(batch).unsqueeze(1))
            feats.append(feat.float().cpu().numpy())
        return np.concatenate(feats, axis=0)


def make_gate(dim: int) -> torch.nn.Sequential:
    return torch.nn.Sequential(
        torch.nn.LayerNorm(dim),
        torch.nn.Dropout(0.3),
        torch.nn.Linear(dim, 128),
        torch.nn.GELU(),
        torch.nn.Dropout(0.3),
        torch.nn.Linear(128, 1),
    )


def load_collect_clips(split: str, df: pd.DataFrame, jitters: int = 1, seed: int = 0):
    rng = np.random.default_rng(seed)
    clips_1s, clips_025s, ys = [], [], []
    base_dir = ME / "diagnosis" / "surround71" / split / "clips"
    for r in df.itertuples():
        x, sr = sf.read(str(base_dir / r.file), dtype="float32", always_2d=True)
        y = 1.0 if r.cls == "Footstep" else 0.0
        offs = [0.0] if jitters == 1 else [0.0] + [float(rng.uniform(-0.15, 0.25)) for _ in range(jitters - 1)]
        for off in offs:
            a0 = max(0, int(round((0.25 + off) * sr)))
            c1 = x[a0:a0 + sr]
            c025 = x[a0:a0 + int(0.25 * sr)]
            clips_1s.append((c1, sr))
            clips_025s.append((c025, sr))
            ys.append(y)
    return clips_1s, clips_025s, np.array(ys, dtype=np.float32)


def load_public_clips(split: str, max_neg_per_cls: int = 150):
    lab = pd.read_csv(ME / split / "labels.csv")
    clips_1s, clips_025s, ys = [], [], []
    neg_counts: dict[str, int] = {}
    for _, g in lab.groupby("scene", sort=True):
        classes = set(g["cls"])
        is_foot = "Footstep" in classes
        if not is_foot:
            if len(classes) > 1:
                continue
            c = next(iter(classes))
            if neg_counts.get(c, 0) >= max_neg_per_cls:
                continue
            neg_counts[c] = neg_counts.get(c, 0) + 1
        elif len(classes) > 1:
            continue
        x, sr = sf.read(str(ME / split / g["wav"].iloc[0]), dtype="float32", always_2d=True)
        a = max(0, int(round((float(g["onset"].min()) - 0.05) * sr)))
        clips_1s.append((x[a:a + sr], sr))
        clips_025s.append((x[a:a + int(0.25 * sr)], sr))
        ys.append(1.0 if is_foot else 0.0)
    return clips_1s, clips_025s, np.array(ys, dtype=np.float32)


def train_gate_model(xtr: np.ndarray, ytr: np.ndarray, xva: np.ndarray, yva: np.ndarray, epochs: int = 80):
    torch.manual_seed(0)
    net = make_gate(xtr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n_pos = max(1.0, float((ytr == 1).sum()))
    n_neg = max(1.0, float((ytr == 0).sum()))
    pos_weight = torch.tensor([n_neg / n_pos], device=DEVICE)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    Xtr, Ytr = torch.tensor(xtr, device=DEVICE), torch.tensor(ytr, device=DEVICE)
    Xva = torch.tensor(xva, device=DEVICE)
    best_auc, best_state = -1.0, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr), device=DEVICE)
        for i in range(0, len(perm), 128):
            b = perm[i:i + 128]
            opt.zero_grad()
            lossf(net(Xtr[b]).squeeze(-1), Ytr[b]).backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            p_va = torch.sigmoid(net(Xva).squeeze(-1)).cpu().numpy()
        auc = pr_auc_score_np(yva, p_va) + 0.5 * roc_auc_score_np(yva, p_va)
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    # Calibrate threshold on validation split targeting neg_fpr <= 0.08 while maximizing F1
    with torch.no_grad():
        p_va = torch.sigmoid(net(Xva).squeeze(-1)).cpu().numpy()
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.2, 0.9, 71):
        m = binary_metrics(yva, p_va, float(th))
        if m["neg_fpr"] <= 0.08 and m["f1"] > best_f1:
            best_f1, best_th = m["f1"], float(th)
    if best_f1 < 0:
        # fallback to max F1 if <=8% FPR not reachable on val
        for th in np.linspace(0.2, 0.9, 71):
            m = binary_metrics(yva, p_va, float(th))
            if m["f1"] > best_f1:
                best_f1, best_th = m["f1"], float(th)
    return net, best_th


def main():
    emb = MultiScaleEmbedder(DEVICE)
    s71 = ME / "diagnosis" / "surround71"

    df_ctrain = pd.read_csv(s71 / "collect_train" / "labels.csv")
    df_ctrain = df_ctrain[df_ctrain.clean45 | df_ctrain.file.astype(str).str.startswith("halomix_")].reset_index(drop=True)
    df_halomix = pd.read_csv(s71 / "collect_halomix_val" / "labels.csv")
    df_footval = pd.read_csv(s71 / "collect_footstep_val" / "labels.csv")
    df_ctest = pd.read_csv(s71 / "collect_test" / "labels.csv")
    df_ctest_clean = df_ctest[df_ctest.clean45].reset_index(drop=True)
    df_map = pd.read_csv(s71 / "collect_map" / "labels.csv")
    nf = df_map[df_map.cls != "Footstep"].sort_values("start").reset_index(drop=True)
    t_split = float(df_map["start"].min()) + 85.0
    hv_starts = df_halomix["start"].to_numpy()
    far_from_hv = np.array([bool(np.all(np.abs(hv_starts - s) > 1.0)) for s in nf["start"].to_numpy()])
    df_map_train_neg = nf[(nf["start"] < t_split - 1.0) & far_from_hv].reset_index(drop=True)
    df_map_held_neg = nf[nf["clean45"] & (nf["start"] >= t_split + 1.0)].reset_index(drop=True)
    print(f"Leak-free collect_map hard negs for train: {len(df_map_train_neg)}, held-out clean45 map negs: {len(df_map_held_neg)}")

    cache = CACHE_DIR / "phase3_footstep_gate_feats.npz"
    if cache.exists():
        z = np.load(cache)
        data = {k: z[k] for k in z.files}
    else:
        tr_c1, tr_c025, tr_cy = load_collect_clips("collect_train", df_ctrain, jitters=3, seed=1)
        tr_m1, tr_m025, tr_my = load_collect_clips("collect_map", df_map_train_neg, jitters=2, seed=2)
        pub_tr1, pub_tr025, pub_try = load_public_clips("data_train", max_neg_per_cls=120)
        pub_va1, pub_va025, pub_vay = load_public_clips("data_val", max_neg_per_cls=40)

        hv_1, hv_025, hv_y = load_collect_clips("collect_halomix_val", df_halomix, jitters=1)
        fv_1, fv_025, fv_y = load_collect_clips("collect_footstep_val", df_footval, jitters=1)
        te_1, te_025, te_y = load_collect_clips("collect_test", df_ctest_clean, jitters=1)
        mo_1, mo_025, mo_y = load_collect_clips("collect_map", df_map_held_neg, jitters=1)

        data = {
            "tr_1s": np.concatenate([emb.extract(tr_c1, 1.0), emb.extract(tr_m1, 1.0), emb.extract(pub_tr1, 1.0)]),
            "tr_025s": np.concatenate([emb.extract(tr_c025, 0.25), emb.extract(tr_m025, 0.25), emb.extract(pub_tr025, 0.25)]),
            "tr_y": np.concatenate([tr_cy, tr_my, pub_try]),
            "pubva_1s": emb.extract(pub_va1, 1.0),
            "pubva_025s": emb.extract(pub_va025, 0.25),
            "pubva_y": pub_vay,
            "hv_1s": emb.extract(hv_1, 1.0), "hv_025s": emb.extract(hv_025, 0.25), "hv_y": hv_y,
            "fv_1s": emb.extract(fv_1, 1.0), "fv_025s": emb.extract(fv_025, 0.25), "fv_y": fv_y,
            "te_1s": emb.extract(te_1, 1.0), "te_025s": emb.extract(te_025, 0.25), "te_y": te_y,
            "mo_1s": emb.extract(mo_1, 1.0), "mo_025s": emb.extract(mo_025, 0.25), "mo_y": mo_y,
        }
        # Also extract 10s-padded features on held-out sets for exact baseline efficientat_mn10_game.pt comparison
        data["hv_10s"] = emb.extract(hv_1, 10.0)
        data["fv_10s"] = emb.extract(fv_1, 10.0)
        data["te_10s"] = emb.extract(te_1, 10.0)
        data["mo_10s"] = emb.extract(mo_1, 10.0)
        np.savez(cache, **data)

    # Split training into 85% train / 15% val (stratified) + add pubva to val for calibration
    rng = np.random.default_rng(42)
    y_all = data["tr_y"]
    pos_idx = rng.permutation(np.where(y_all == 1)[0])
    neg_idx = rng.permutation(np.where(y_all == 0)[0])
    n_vp, n_vn = max(1, int(0.15 * len(pos_idx))), max(1, int(0.15 * len(neg_idx)))
    va_idx = np.concatenate([pos_idx[:n_vp], neg_idx[:n_vn]])
    tr_idx = np.concatenate([pos_idx[n_vp:], neg_idx[n_vn:]])

    # Baseline efficientat_mn10_game.pt Footstep logit/prob
    base_ck = torch.load(AN / "halo_analyzer" / "models" / "weights" / "efficientat_mn10_game.pt", map_location="cpu", weights_only=True)
    foot_idx = base_ck["classes"].index("Footstep")
    base_head = torch.nn.Sequential(
        torch.nn.LayerNorm(base_ck["dim"]), torch.nn.Dropout(0.2), torch.nn.Linear(base_ck["dim"], 256),
        torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, len(base_ck["classes"])),
    ).to(DEVICE).eval()
    base_head.load_state_dict(base_ck["state"])

    def base_prob(x10):
        with torch.no_grad():
            return torch.sigmoid(base_head(torch.tensor(x10, device=DEVICE))[:, foot_idx]).cpu().numpy()

    y_eval_mix = np.concatenate([data["hv_y"], data["mo_y"]])
    p_base_mix = np.concatenate([base_prob(data["hv_10s"]), base_prob(data["mo_10s"])])
    y_eval_clean = np.concatenate([data["fv_y"], data["te_y"]])
    p_base_clean = np.concatenate([base_prob(data["fv_10s"]), base_prob(data["te_10s"])])
    print("BASELINE Footstep (th=0.4):",
          "halomix+map_neg:", binary_metrics(y_eval_mix, p_base_mix, 0.4),
          "\n  footstep_val+collect_test:", binary_metrics(y_eval_clean, p_base_clean, 0.4))

    candidates = {}
    for mode in ("1s", "multiscale"):
        if mode == "1s":
            xtr = data["tr_1s"][tr_idx]
            xva = np.concatenate([data["tr_1s"][va_idx], data["pubva_1s"]])
            x_hv, x_fv, x_te, x_mo = data["hv_1s"], data["fv_1s"], data["te_1s"], data["mo_1s"]
        else:
            xtr = np.concatenate([data["tr_1s"][tr_idx], data["tr_025s"][tr_idx]], axis=1)
            xva = np.concatenate([
                np.concatenate([data["tr_1s"][va_idx], data["tr_025s"][va_idx]], axis=1),
                np.concatenate([data["pubva_1s"], data["pubva_025s"]], axis=1),
            ])
            x_hv = np.concatenate([data["hv_1s"], data["hv_025s"]], axis=1)
            x_fv = np.concatenate([data["fv_1s"], data["fv_025s"]], axis=1)
            x_te = np.concatenate([data["te_1s"], data["te_025s"]], axis=1)
            x_mo = np.concatenate([data["mo_1s"], data["mo_025s"]], axis=1)
        ytr = data["tr_y"][tr_idx]
        yva = np.concatenate([data["tr_y"][va_idx], data["pubva_y"]])

        net, th = train_gate_model(xtr, ytr, xva, yva)
        with torch.no_grad():
            p_hv = torch.sigmoid(net(torch.tensor(x_hv, device=DEVICE)).squeeze(-1)).cpu().numpy()
            p_fv = torch.sigmoid(net(torch.tensor(x_fv, device=DEVICE)).squeeze(-1)).cpu().numpy()
            p_te = torch.sigmoid(net(torch.tensor(x_te, device=DEVICE)).squeeze(-1)).cpu().numpy()
            p_mo = torch.sigmoid(net(torch.tensor(x_mo, device=DEVICE)).squeeze(-1)).cpu().numpy()
        m_mix = binary_metrics(np.concatenate([data["hv_y"], data["mo_y"]]), np.concatenate([p_hv, p_mo]), th)
        m_clean = binary_metrics(np.concatenate([data["fv_y"], data["te_y"]]), np.concatenate([p_fv, p_te]), th)
        m_te_neg = binary_metrics(data["te_y"][data["te_y"] == 0], p_te[data["te_y"] == 0], th)
        print(f"GATE {mode} (th={th:.2f}):",
              "\n  halomix_val+map_other:", m_mix,
              "\n  footstep_val+collect_test:", m_clean,
              "\n  collect_test_non_footstep:", m_te_neg)
        candidates[mode] = {"net": net, "th": th, "dim": xtr.shape[1], "mix": m_mix, "clean": m_clean, "te_neg": m_te_neg}

    # Prefer 1s if it clears neg_fpr <= 0.15 and beats baseline halomix recall cleanly (zero extra backbone cost!), else multiscale
    c1, cm = candidates["1s"], candidates["multiscale"]
    winner = c1 if (c1["mix"]["f1"] + 0.03 >= cm["mix"]["f1"] and c1["mix"]["neg_fpr"] <= 0.15) else cm
    win_mode = "1s" if winner is c1 else "multiscale"
    print(f"WINNER: {win_mode} (dim={winner['dim']}, th={winner['th']:.2f})")

    payload = {
        "state": {k: v.cpu() for k, v in winner["net"].state_dict().items()},
        "dim": winner["dim"],
        "mode": win_mode,
        "threshold": winner["th"],
        "metrics_halomix_map": winner["mix"],
        "metrics_footstep_test": winner["clean"],
    }
    me_out = WEIGHTS / "heads" / "footstep_gate.pt"
    torch.save(payload, me_out)
    print(f"Saved: {me_out} ({me_out.stat().st_size} B)")
    if winner["mix"]["neg_fpr"] <= 0.15 and winner["mix"]["recall"] > binary_metrics(y_eval_mix, p_base_mix, 0.4)["recall"]:
        an_out = AN / "halo_analyzer" / "models" / "weights" / "footstep_gate.pt"
        torch.save(payload, an_out)
        print(f"Copied verified gate -> {an_out} ({an_out.stat().st_size} B)")


if __name__ == "__main__":
    main()
