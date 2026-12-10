"""Track 2 A/B follow-up:
  A) Domain-balanced frozen-embedding Footstep gate (eliminating 12:1 halomix_* map shortcut)
  B) Frozen-BN features[16] fine-tuning (lr=1e-5 on backbone features[16], all BatchNorm frozen eval)

Evaluates on the exact same leak-free held-out splits as train_phase3_footstep_gate.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "HaloOverlay" / "training" / "diagnosis"))

from train_phase3_footstep_gate import (  # noqa: E402
    AN,
    DEVICE,
    ME,
    SR,
    WEIGHTS,
    MultiScaleEmbedder,
    binary_metrics,
    load_collect_clips,
    load_public_clips,
    make_gate,
    pr_auc_score_np,
    roc_auc_score_np,
    train_gate_model,
)


def clips_to_mel_cpu(emb: MultiScaleEmbedder, clips: list[tuple[np.ndarray, int]], target_s: float = 1.0) -> torch.Tensor:
    target_len = int(round(target_s * SR))
    mels = []
    with torch.no_grad():
        for i in range(0, len(clips), 64):
            batch = torch.cat([emb._to_len(a, sr, target_len) for a, sr in clips[i:i + 64]], dim=0)
            mels.append(emb.mel(batch).unsqueeze(1).cpu())
    return torch.cat(mels, dim=0)


def eval_split_report(name: str, y_mix, p_mix, y_clean, p_clean, y_te_neg, p_te_neg, th: float):
    m_mix = binary_metrics(y_mix, p_mix, th)
    m_clean = binary_metrics(y_clean, p_clean, th)
    m_teneg = binary_metrics(y_te_neg, p_te_neg, th)
    print(f"{name} (th={th:.2f}):", flush=True)
    print(f"  halomix_val+map_other:     {m_mix}", flush=True)
    print(f"  footstep_val+collect_test: {m_clean}", flush=True)
    print(f"  collect_test_non_footstep: {m_teneg}", flush=True)
    return m_mix, m_clean


def main():
    s71 = ME / "diagnosis" / "surround71"
    df_ctrain_all = pd.read_csv(s71 / "collect_train" / "labels.csv")
    is_hm = df_ctrain_all.file.astype(str).str.startswith("halomix_")
    df_ctrain_clean = df_ctrain_all[df_ctrain_all.clean45 & ~is_hm].reset_index(drop=True)
    df_halomix_tr = df_ctrain_all[is_hm].sample(n=min(33, int(is_hm.sum())), random_state=42).reset_index(drop=True)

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

    tr_c1, _, tr_cy = load_collect_clips("collect_train", df_ctrain_clean, jitters=3, seed=1)
    tr_h1, _, tr_hy = load_collect_clips("collect_train", df_halomix_tr, jitters=2, seed=7)
    tr_m1, _, tr_my = load_collect_clips("collect_map", df_map_train_neg, jitters=2, seed=2)
    pub_tr1, _, pub_try = load_public_clips("data_train", max_neg_per_cls=120)
    pub_va1, _, pub_vay = load_public_clips("data_val", max_neg_per_cls=40)

    hv_1, _, hv_y = load_collect_clips("collect_halomix_val", df_halomix, jitters=1)
    fv_1, _, fv_y = load_collect_clips("collect_footstep_val", df_footval, jitters=1)
    te_1, _, te_y = load_collect_clips("collect_test", df_ctest_clean, jitters=1)
    mo_1, _, mo_y = load_collect_clips("collect_map", df_map_held_neg, jitters=1)

    emb = MultiScaleEmbedder(DEVICE)
    f_c = emb.extract(tr_c1, 1.0)
    f_h = emb.extract(tr_h1, 1.0)
    f_m = emb.extract(tr_m1, 1.0)
    f_p = emb.extract(pub_tr1, 1.0)
    f_pva = emb.extract(pub_va1, 1.0)
    f_hv = emb.extract(hv_1, 1.0)
    f_fv = emb.extract(fv_1, 1.0)
    f_te = emb.extract(te_1, 1.0)
    f_mo = emb.extract(mo_1, 1.0)

    y_mix = np.concatenate([hv_y, mo_y])
    y_clean = np.concatenate([fv_y, te_y])
    te_neg_mask = (te_y == 0)

    # A1: Clean-only collect_train + balanced map negatives (NO halomix shortcut in train)
    # A2: Domain-balanced (33 halomix_* + 33 map negatives)
    for label, feats_list, ys_list in (
        ("A1_frozen_no_halomix", [f_c, f_m, f_p], [tr_cy, tr_my, pub_try]),
        ("A2_frozen_bal_halomix", [f_c, f_h, f_m, f_p], [tr_cy, tr_hy, tr_my, pub_try]),
    ):
        X = np.concatenate(feats_list)
        Y = np.concatenate(ys_list)
        rng = np.random.default_rng(42)
        pi = rng.permutation(np.where(Y == 1)[0])
        ni = rng.permutation(np.where(Y == 0)[0])
        vp, vn = max(1, int(0.15 * len(pi))), max(1, int(0.15 * len(ni)))
        va_idx = np.concatenate([pi[:vp], ni[:vn]])
        tr_idx = np.concatenate([pi[vp:], ni[vn:]])
        net, th = train_gate_model(X[tr_idx], Y[tr_idx], np.concatenate([X[va_idx], f_pva]), np.concatenate([Y[va_idx], pub_vay]))
        with torch.no_grad():
            p_hv = torch.sigmoid(net(torch.tensor(f_hv, device=DEVICE)).squeeze(-1)).cpu().numpy()
            p_fv = torch.sigmoid(net(torch.tensor(f_fv, device=DEVICE)).squeeze(-1)).cpu().numpy()
            p_te = torch.sigmoid(net(torch.tensor(f_te, device=DEVICE)).squeeze(-1)).cpu().numpy()
            p_mo = torch.sigmoid(net(torch.tensor(f_mo, device=DEVICE)).squeeze(-1)).cpu().numpy()
        eval_split_report(label, y_mix, np.concatenate([p_hv, p_mo]), y_clean, np.concatenate([p_fv, p_te]), te_y[te_neg_mask], p_te[te_neg_mask], th)

    # B: Frozen-BN features[16] fine-tuning at lr=1e-5 (on domain-balanced clips: clean + 33 halomix + 33 map neg + public)
    mel_all = torch.cat([
        clips_to_mel_cpu(emb, tr_c1),
        clips_to_mel_cpu(emb, tr_h1),
        clips_to_mel_cpu(emb, tr_m1),
        clips_to_mel_cpu(emb, pub_tr1),
    ], dim=0)
    y_all = np.concatenate([tr_cy, tr_hy, tr_my, pub_try])
    rng = np.random.default_rng(42)
    pi = rng.permutation(np.where(y_all == 1)[0])
    ni = rng.permutation(np.where(y_all == 0)[0])
    vp, vn = max(1, int(0.15 * len(pi))), max(1, int(0.15 * len(ni)))
    va_idx = np.concatenate([pi[:vp], ni[:vn]])
    tr_idx = np.concatenate([pi[vp:], ni[vn:]])

    mel_va = torch.cat([mel_all[va_idx], clips_to_mel_cpu(emb, pub_va1)], dim=0)
    y_va = np.concatenate([y_all[va_idx], pub_vay])
    mel_hv = clips_to_mel_cpu(emb, hv_1)
    mel_fv = clips_to_mel_cpu(emb, fv_1)
    mel_te = clips_to_mel_cpu(emb, te_1)
    mel_mo = clips_to_mel_cpu(emb, mo_1)

    backbone = emb.model
    backbone.requires_grad_(False)
    backbone.eval()
    # Unfreeze ONLY conv weights/bias inside features[16], keeping all BatchNorm frozen in eval mode
    f16_params = []
    for m in backbone.features[16].modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()
            m.requires_grad_(False)
        elif hasattr(m, "weight") and not isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.requires_grad_(True)
            f16_params.extend([p for p in m.parameters(recurse=False) if p.requires_grad])

    gate = make_gate(960).to(DEVICE)
    opt = torch.optim.AdamW([
        {"params": f16_params, "lr": 1e-5, "weight_decay": 1e-2},
        {"params": gate.parameters(), "lr": 3e-4, "weight_decay": 2e-2},
    ])
    epochs = 20
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    y_tr = y_all[tr_idx]
    pos_w = torch.tensor([max(1.0, float((y_tr == 0).sum())) / max(1.0, float((y_tr == 1).sum()))], device=DEVICE)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    mel_tr = mel_all[tr_idx]
    Y_tr_t = torch.tensor(y_tr, device=DEVICE)
    best_score, best_state = -1.0, None
    for ep in range(epochs):
        gate.train()
        backbone.eval()  # keep all BN layers frozen
        perm = torch.randperm(len(mel_tr))
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            xb = mel_tr[b].to(DEVICE)
            opt.zero_grad()
            with torch.autocast("cuda", enabled=(DEVICE == "cuda")):
                _, feat = backbone(xb)
            loss = lossf(gate(feat.float()).squeeze(-1), Y_tr_t[b])
            loss.backward()
            opt.step()
        sched.step()

        gate.eval()
        p_va = []
        with torch.no_grad():
            for i in range(0, len(mel_va), 128):
                with torch.autocast("cuda", enabled=(DEVICE == "cuda")):
                    _, feat = backbone(mel_va[i:i + 128].to(DEVICE))
                p_va.append(torch.sigmoid(gate(feat.float()).squeeze(-1)).cpu().numpy())
        p_va_np = np.concatenate(p_va)
        sc = pr_auc_score_np(y_va, p_va_np) + 0.5 * roc_auc_score_np(y_va, p_va_np)
        if sc > best_score:
            best_score = sc
            best_state = (
                {k: v.detach().cpu().clone() for k, v in backbone.features[16].state_dict().items()},
                {k: v.detach().cpu().clone() for k, v in gate.state_dict().items()},
            )

    backbone.features[16].load_state_dict(best_state[0])
    gate.load_state_dict(best_state[1])
    gate.eval()

    def pred_mel(mt: torch.Tensor) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for i in range(0, len(mt), 128):
                with torch.autocast("cuda", enabled=(DEVICE == "cuda")):
                    _, feat = backbone(mt[i:i + 128].to(DEVICE))
                outs.append(torch.sigmoid(gate(feat.float()).squeeze(-1)).cpu().numpy())
        return np.concatenate(outs)

    p_va_np = pred_mel(mel_va)
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.2, 0.9, 71):
        m = binary_metrics(y_va, p_va_np, float(th))
        if m["neg_fpr"] <= 0.08 and m["f1"] > best_f1:
            best_f1, best_th = m["f1"], float(th)
    if best_f1 < 0:
        best_th = 0.5

    p_hv, p_fv, p_te, p_mo = pred_mel(mel_hv), pred_mel(mel_fv), pred_mel(mel_te), pred_mel(mel_mo)
    m_mix, m_clean = eval_split_report(
        "B_finetune_f16_frozenBN", y_mix, np.concatenate([p_hv, p_mo]),
        y_clean, np.concatenate([p_fv, p_te]), te_y[te_neg_mask], p_te[te_neg_mask], best_th,
    )

    if m_mix["neg_fpr"] <= 0.15 and m_mix["recall"] > 0.250:
        payload = {
            "state": best_state[1],
            "features16_state": best_state[0],
            "dim": 960,
            "mode": "1s_f16",
            "threshold": best_th,
            "metrics_halomix_map": m_mix,
            "metrics_footstep_test": m_clean,
        }
        me_out = WEIGHTS / "heads" / "footstep_gate.pt"
        an_out = AN / "halo_analyzer" / "models" / "weights" / "footstep_gate.pt"
        torch.save(payload, me_out)
        torch.save(payload, an_out)
        print(f"Copied verified f16 gate -> {an_out} ({an_out.stat().st_size} B)", flush=True)


if __name__ == "__main__":
    main()
