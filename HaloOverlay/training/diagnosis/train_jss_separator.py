"""M4B: Train Joint Separation-SED (`jss_sep_sed.pt`) on 2h/epoch online stereo synth.

Initializes separator from `neural_sep_3stem.pt`, backbone from Frozen-BN `mn10_as`, and `sed_head`
from `efficientat_mn10_short.pt`, then trains jointly with:
  L = L_sep (PIT SI-SDR + MR-STFT) + 0.8 * L_stem_SED + 0.6 * L_mix_SED + 0.5 * L_act

STRICT ZERO LEAKAGE:
  - Uses ONLY `OnlineSynth2H(split="train", layout="stereo", return_stems=True)` (7,200 s/epoch).
  - Validates strictly on `OnlineSynth2H(split="val", layout="stereo", return_stems=True)`.
"""
import copy
import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
ME = ROOT / "HaloOverlay" / "training"
AN = ROOT / "HaloOverlay" / "analyzer"
os.environ.setdefault("HF_HOME", str(ME / "hf-cache"))

sys.path.insert(0, str(AN))
sys.path.insert(0, str(ME))
sys.path.insert(0, str(ME / "diagnosis"))

from adapters._common import CLASSES  # noqa: E402
from eval_gpu_classifier import compute_macro_f1  # noqa: E402
from halo_analyzer.models.jss_separator import JointSepSEDModel  # noqa: E402
from online_synth_2h import OnlineSynth2H  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PERMS_3 = list(itertools.permutations(range(3)))


def si_sdr(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    e = est - est.mean(dim=-1, keepdim=True)
    r = ref - ref.mean(dim=-1, keepdim=True)
    r_pow = r.pow(2).sum(dim=-1, keepdim=True).clamp(min=eps)
    alpha = (e * r).sum(dim=-1, keepdim=True) / r_pow
    proj = alpha * r
    noise = e - proj
    return 10.0 * torch.log10(proj.pow(2).sum(dim=-1).clamp(min=eps) / noise.pow(2).sum(dim=-1).clamp(min=eps))


def mr_stft_loss(est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    tot = est.new_zeros(est.shape[0])
    for n_fft in (512, 1024, 2048):
        hop = n_fft // 4
        win = torch.hann_window(n_fft, device=est.device)
        es = torch.stft(est, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
        rs = torch.stft(ref, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
        em = torch.sqrt(es.real ** 2 + es.imag ** 2 + 1e-8)
        rm = torch.sqrt(rs.real ** 2 + rs.imag ** 2 + 1e-8)
        sc = torch.sqrt((rm - em).pow(2).sum(dim=(-2, -1)) + 1e-8) / (torch.sqrt(rm.pow(2).sum(dim=(-2, -1)) + 1e-8) + 1e-5)
        mag = (torch.log(rm.clamp(min=1e-5)) - torch.log(em.clamp(min=1e-5))).abs().mean(dim=(-2, -1))
        tot = tot + sc + mag
    return tot / 3.0


def pit_sep_loss_and_perm(est: torch.Tensor, ref: torch.Tensor, act: torch.Tensor):
    """PIT over 3! permutations: compute SI-SDR + MR-STFT ONLY on active stems to avoid 0/0 NaNs."""
    b = est.shape[0]
    act_bool = act > 0.5
    perm_losses = []
    for p in PERMS_3:
        ep = est[:, p, :]
        # Empty stem RMS penalty (safe sqrt with +1e-10)
        ep_rms = torch.sqrt(ep.pow(2).mean(dim=-1) + 1e-10)
        l_p = (ep_rms * (1.0 - act)) * 5.0
        if act_bool.any():
            e_act = ep[act_bool]
            r_act = ref[act_bool]
            l_act = 0.1 * (-si_sdr(e_act, r_act)) + mr_stft_loss(e_act, r_act)
            l_p = l_p.clone()
            l_p[act_bool] = l_act
        perm_losses.append(l_p.mean(dim=1))
    stack = torch.stack(perm_losses, dim=1)  # (B, 6)
    best_idx = stack.argmin(dim=1)
    best_loss = stack.gather(1, best_idx[:, None]).mean()
    perms_t = torch.tensor(PERMS_3, device=est.device, dtype=torch.long)
    best_perm = perms_t[best_idx]  # (B, 3) mapping ref_k -> est_idx
    return best_loss, best_perm


@torch.no_grad()
def eval_jss_val(model: JointSepSEDModel, val_batches: list[dict], amp_dtype) -> dict:
    model.eval()
    sdris, stem_ps, stem_ys, act_ps, act_ys = [], [], [], [], []
    for vb in val_batches:
        xb, stems_gt, stem_cls, stem_act = vb["x"], vb["stems"], vb["stem_cls"], vb["stem_act"]
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
            stems_est, st_act_lg, st_sed_lg, _, _ = model(xb)
        stems_est = stems_est.float()
        _, perm = pit_sep_loss_and_perm(stems_est, stems_gt, stem_act)
        # Gather estimated stems & predictions aligned to GT stems
        idx_3 = perm.unsqueeze(-1).expand(-1, -1, stems_est.shape[-1])
        est_al = torch.gather(stems_est, 1, idx_3)
        act_al = torch.gather(torch.sigmoid(st_act_lg.float()[:, :, 0]), 1, perm)
        sed_al = torch.gather(torch.sigmoid(st_sed_lg.float()), 1, perm.unsqueeze(-1).expand(-1, -1, len(CLASSES)))

        mono_in = 0.5 * (xb[:, 0] + xb[:, 1])
        for i in range(len(xb)):
            for k in range(3):
                if stem_act[i, k] > 0.5:
                    sdri = si_sdr(est_al[i, k:k + 1], stems_gt[i, k:k + 1]) - si_sdr(mono_in[i:i + 1], stems_gt[i, k:k + 1])
                    sdris.append(float(sdri.item()))
                    stem_ps.append(sed_al[i, k].cpu().numpy())
                    stem_ys.append(stem_cls[i, k].cpu().numpy())
        act_ps.append(act_al.cpu().numpy())
        act_ys.append(stem_act.cpu().numpy())

    mf1 = compute_macro_f1(np.stack(stem_ps), np.stack(stem_ys), 0.4)
    ap, ay = np.concatenate(act_ps), np.concatenate(act_ys)
    empty_fp = float((ap[ay < 0.5] >= 0.35).mean()) if (ay < 0.5).any() else 0.0
    return {
        "val_sdri": round(float(np.mean(sdris)), 3),
        "val_stem_mf1": round(mf1, 4),
        "empty_stem_fpr": round(empty_fp, 4),
    }


def main():
    torch.manual_seed(0)
    syn_tr = OnlineSynth2H(split="train", layout="stereo", device=DEVICE, seed=5026)
    syn_va = OnlineSynth2H(split="val", layout="stereo", device=DEVICE, seed=8026)
    rng_va = np.random.default_rng(8026)
    val_batches = [syn_va.sample_batch(32, rng_va, return_stems=True, include_zt=True) for _ in range(16)]

    model = JointSepSEDModel(CLASSES, use_pretrained_eat=True).to(DEVICE)
    # Initialize separator from Stage 2 neural_sep_3stem.pt and sed_head from efficientat_mn10_short.pt
    sep_ck = AN / "halo_analyzer" / "models" / "weights" / "neural_sep_3stem.pt"
    if sep_ck.is_file():
        model.sep.load_state_dict(torch.load(sep_ck, map_location="cpu", weights_only=True)["state"])
        print(f"Initialized sep from {sep_ck.name}", flush=True)
    short_ck = ME / "weights" / "heads" / "efficientat_mn10_short.pt"
    if not short_ck.is_file():
        short_ck = AN / "halo_analyzer" / "models" / "weights" / "efficientat_mn10_short.pt"
    if short_ck.is_file():
        model.sed_head.load_state_dict(torch.load(short_ck, map_location="cpu", weights_only=True)["state"])
        print(f"Initialized sed_head from {short_ck.name}", flush=True)

    # Freeze ALL BatchNorms in mn10_as + unfreeze upper features[12..16] gently
    model.eat.requires_grad_(False)
    model.freeze_eat_bn()
    eat_params = []
    for idx in range(12, len(model.eat.features)):
        for m in model.eat.features[idx].modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval(); m.requires_grad_(False)
            elif len(list(m.children())) == 0:
                for p in m.parameters(recurse=False):
                    p.requires_grad_(True); eat_params.append(p)
    sep_params = list(model.sep.parameters())
    head_params = list(model.act_head.parameters()) + list(model.sed_head.parameters())

    epochs = 6
    steps_per_ep = 225  # 7,200 s / epoch (2.0 h/epoch)
    batch_size = 32
    opt = torch.optim.AdamW([
        {"params": sep_params, "lr": 1.5e-4, "weight_decay": 1e-4},
        {"params": eat_params, "lr": 2e-5, "weight_decay": 1e-2},
        {"params": head_params, "lr": 2e-4, "weight_decay": 1e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    amp_dtype = torch.bfloat16 if (DEVICE == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    ema.freeze_eat_bn()

    rng_tr = np.random.default_rng(123)
    best_sc, best_ep, best_state = -1e9, -1, None
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        model.freeze_eat_bn()
        ep_loss = 0.0
        for _ in range(steps_per_ep):
            bt = syn_tr.sample_batch(batch_size, rng_tr, return_stems=True, include_zt=True)
            xb, stems_gt, stem_cls, stem_act = bt["x"], bt["stems"], bt["stem_cls"], bt["stem_act"]
            mix_y = bt["sed"].max(dim=1).values
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=False):
                stems_est = model.sep(xb.float())
            mono_mix = 0.5 * (xb[:, 0] + xb[:, 1])
            all_wavs = torch.cat([stems_est.reshape(len(xb) * 3, -1), mono_mix], dim=0)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
                act_lg, sed_lg = model.classify_mono_batch(all_wavs)
            n_s = len(xb) * 3
            st_act_lg = act_lg[:n_s].view(len(xb), 3, 1).float()
            st_sed_lg = sed_lg[:n_s].view(len(xb), 3, len(CLASSES)).float()
            mix_act_lg = act_lg[n_s:].float()
            mix_sed_lg = sed_lg[n_s:].float()

            l_sep, perm = pit_sep_loss_and_perm(stems_est, stems_gt, stem_act)
            # Align predicted stem logits to GT stem ordering via perm
            act_al = torch.gather(st_act_lg[:, :, 0], 1, perm)
            sed_al = torch.gather(st_sed_lg, 1, perm.unsqueeze(-1).expand(-1, -1, len(CLASSES)))

            l_act = F.binary_cross_entropy_with_logits(act_al, stem_act * 0.98 + 0.01)
            mix_has_target = (stem_act.max(dim=1).values > 0.5).float()
            l_act = 0.75 * l_act + 0.25 * F.binary_cross_entropy_with_logits(mix_act_lg[:, 0], mix_has_target * 0.98 + 0.01)

            act_mask = stem_act > 0.5
            if act_mask.any():
                l_stem_sed = F.binary_cross_entropy_with_logits(sed_al[act_mask], stem_cls[act_mask] * 0.98 + 0.01)
            else:
                l_stem_sed = sed_al.sum() * 0.0
            l_mix_sed = F.binary_cross_entropy_with_logits(mix_sed_lg, mix_y * 0.98 + 0.01)

            loss = l_sep + 0.8 * l_stem_sed + 0.6 * l_mix_sed + 0.5 * l_act
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), model.parameters()):
                    if pn.requires_grad:
                        pe.mul_(0.994).add_(pn, alpha=0.006)
            ep_loss += float(loss.item())
        sched.step()

        vm = eval_jss_val(ema, val_batches, amp_dtype)
        sc = 0.25 * vm["val_sdri"] + vm["val_stem_mf1"] - 0.5 * vm["empty_stem_fpr"]
        print(
            f"JSS ep {ep+1:2d}/{epochs} ({time.perf_counter()-t0:.0f}s): loss={ep_loss/steps_per_ep:.3f} "
            f"val_sdri={vm['val_sdri']:.3f} dB val_stem_mf1={vm['val_stem_mf1']:.4f} empty_fpr={vm['empty_stem_fpr']:.4f}",
            flush=True,
        )
        if sc > best_sc:
            best_sc, best_ep = sc, ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}

    out_path = ME / "weights" / "jss_sep_sed.pt"
    torch.save({
        "state": best_state,
        "classes": CLASSES,
        "epoch": best_ep,
        "act_threshold": 0.35,
        "val_score": round(best_sc, 4),
    }, out_path)
    print(f"Saved JSS checkpoint -> {out_path} ({out_path.stat().st_size} B)", flush=True)


if __name__ == "__main__":
    main()
