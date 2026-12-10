"""P3 #5: Train Neural Spatial Target Sound Extraction (`SpatialTSE`) UNet.

Trains a 2-4M param 2D STFT Complex-Ratio-Masking UNet with FiLM `(cos(az), sin(az))`
conditioning on `OnlineSynth2H(split="train", layout="stereo", return_stems=True)`
(7,200 s/epoch) with:
  - SI-SDR waveform loss
  - Multi-resolution STFT spectral convergence + log-mag loss
  - Frozen-BN `mn40_as_ext` (`efficientat_mn40_ft.pt`) target vs interferer BCE consistency

Evaluates on `OnlineSynth2H(split="val")` and compares vs DSP `separate_stereo_tf` on
held-out `data_test2_binaural multi` (320 scenes). Saves `< 12 MB` `spatial_tse.pt` to
`HaloOverlay/analyzer/halo_analyzer/models/weights/` ONLY if beating DSP on `test2 multi`,
else saves to `HaloOverlay/training/weights/spatial_tse.pt`.
"""
import copy
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
ME = ROOT / "HaloOverlay" / "training"
AN = ROOT / "HaloOverlay" / "analyzer"
os.environ.setdefault("HF_HOME", str(ME / "hf-cache"))

sys.path.insert(0, str(AN))
sys.path.insert(0, str(ME))
sys.path.insert(0, str(ME / "diagnosis"))

from adapters._common import CLASSES  # noqa: E402
from eval_2026_seld_ab import load_stereo_scene_split  # noqa: E402
from eval_gpu_classifier import compute_macro_f1, compute_multi_recall, compute_top1  # noqa: E402
from evaluate import fold_front  # noqa: E402
from halo_analyzer.models.head_strong_ensemble import Adapter as StrongEnsembleAdapter  # noqa: E402
from halo_analyzer.models.spatial_tse import Adapter as SpatialTSEAdapter, SpatialTSE  # noqa: E402
from halo_analyzer.separation import separate_stereo_tf  # noqa: E402
from online_synth_2h import OnlineSynth2H  # noqa: E402
from train_strong_backbone import Mn40Classifier, freeze_all_bn  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def si_sdr_vec(est: torch.Tensor, ref: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    est_z = est - est.mean(dim=-1, keepdim=True)
    ref_z = ref - ref.mean(dim=-1, keepdim=True)
    ref_e = ref_z.pow(2).sum(dim=-1, keepdim=True).clamp(min=eps)
    proj = (est_z * ref_z).sum(dim=-1, keepdim=True) * ref_z / ref_e
    noise = est_z - proj
    sdr = 10.0 * torch.log10((proj.pow(2).sum(dim=-1) + eps) / (noise.pow(2).sum(dim=-1) + eps))
    return sdr.clamp(-30.0, 30.0)


def mr_stft_loss(est: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    loss = est.new_zeros(())
    for n_fft, hop in ((256, 64), (512, 160), (1024, 256)):
        win = torch.hann_window(n_fft, device=est.device)
        e_m = torch.stft(est.float(), n_fft, hop, n_fft, win, return_complex=True).abs()
        r_m = torch.stft(ref.float(), n_fft, hop, n_fft, win, return_complex=True).abs()
        sc = torch.norm(r_m - e_m, p="fro", dim=(-2, -1)) / torch.norm(r_m, p="fro", dim=(-2, -1)).clamp(min=1e-5)
        lm = F.l1_loss(torch.log(r_m + 1e-5), torch.log(e_m + 1e-5))
        loss = loss + sc.mean() + lm
    return loss / 3.0


def pick_targets_from_batch(bt: dict, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select 1 active stem per scene -> (stereo (B,2,N), az_deg (B,), ref_mono (B,N), y_target (B,C))."""
    act = bt["stem_act"].cpu().numpy()  # (B, 3)
    bsz = act.shape[0]
    ks = []
    for i in range(bsz):
        valid = np.where(act[i] > 0.5)[0]
        ks.append(int(rng.choice(valid)) if len(valid) else 0)
    idx = torch.tensor(ks, device=DEVICE, dtype=torch.long)
    b_idx = torch.arange(bsz, device=DEVICE)
    return (
        bt["x"],
        bt["stem_az"][b_idx, idx],
        bt["stems"][b_idx, idx],
        bt["stem_cls"][b_idx, idx],
    )


@torch.no_grad()
def eval_val_tse(model: SpatialTSE, mn_m: Mn40Classifier, val_batches: list[tuple], amp_dtype) -> dict:
    model.eval()
    sdrs, stfts, hits = [], [], []
    for xb, az_t, ref, y_t in val_batches:
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
            est = model(xb, az_t)
        sdrs.append(si_sdr_vec(est.float(), ref.float()).cpu())
        stfts.append(float(mr_stft_loss(est.float(), ref.float()).item()))
        mel = mn_m.mel(est.float()).unsqueeze(1)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
            _, feat = mn_m.mn(mel)
            lg = mn_m.head(feat.float())
        pred = lg.argmax(dim=-1).cpu()
        hits.append((pred == y_t.argmax(dim=-1).cpu()).float())
    return {
        "val_si_sdr": round(float(torch.cat(sdrs).mean()), 3),
        "val_mr_stft": round(float(np.mean(stfts)), 4),
        "val_stem_top1": round(float(torch.cat(hits).mean()), 4),
    }


def main():
    torch.manual_seed(0)
    amp_dtype = torch.bfloat16 if (DEVICE == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    chans = (32, 64, 128, 192)
    model = SpatialTSE(chans=chans).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SpatialTSE params={n_params:,} ({n_params / 1e6:.2f}M)", flush=True)

    # Frozen-BN mn40_as_ext teacher for target vs interferer consistency BCE
    mn_m = Mn40Classifier().to(DEVICE)
    mn_ck = torch.load(ME / "weights" / "efficientat_mn40_ft.pt", map_location="cpu", weights_only=True)
    mn_m.load_state_dict(mn_ck["delta_state"], strict=False)
    mn_m.eval().requires_grad_(False)
    freeze_all_bn(mn_m.mn)

    syn_tr = OnlineSynth2H(split="train", layout="stereo", device=DEVICE, seed=7026)
    syn_va = OnlineSynth2H(split="val", layout="stereo", device=DEVICE, seed=9026)

    rng_va = np.random.default_rng(9026)
    val_batches = []
    for _ in range(10):
        bt = syn_va.sample_batch(32, rng_va, return_stems=True, include_zt=False)
        val_batches.append(pick_targets_from_batch(bt, rng_va))

    epochs = 10
    steps_per_ep = 225  # 7,200 s/epoch
    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)
    ema = copy.deepcopy(model).eval().requires_grad_(False)

    rng_tr = np.random.default_rng(42)
    best_sc, best_ep, best_state = -1e9, -1, None
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        ep_loss = 0.0
        for _ in range(steps_per_ep):
            bt = syn_tr.sample_batch(32, rng_tr, return_stems=True, include_zt=False)
            xb, az_t, ref, y_t = pick_targets_from_batch(bt, rng_tr)
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
                est = model(xb, az_t)
            est_f = est.float()
            ref_f = ref.float()

            l_sdr = -si_sdr_vec(est_f, ref_f).mean()
            l_stft = mr_stft_loss(est_f, ref_f)

            # Differentiable mel -> Frozen-BN mn40_as_ext target/interferer BCE
            mel = mn_m.mel(est_f).unsqueeze(1)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(DEVICE == "cuda")):
                _, feat = mn_m.mn(mel)
                lg = mn_m.head(feat.float())
            l_bce = F.binary_cross_entropy_with_logits(lg.float(), y_t * 0.98 + 0.01)

            loss = 0.15 * l_sdr + 1.0 * l_stft + 0.8 * l_bce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.992).add_(pn, alpha=0.008)
            ep_loss += float(loss.item())
        sched.step()

        vm = eval_val_tse(ema, mn_m, val_batches, amp_dtype)
        sc = vm["val_si_sdr"] + 15.0 * vm["val_stem_top1"] - 2.0 * vm["val_mr_stft"]
        print(
            f"TSE ep {ep+1:2d}/{epochs} ({time.perf_counter()-t0:.0f}s): loss={ep_loss/steps_per_ep:.3f} "
            f"si_sdr={vm['val_si_sdr']:.2f}dB mr_stft={vm['val_mr_stft']:.3f} stem_top1={vm['val_stem_top1']:.4f}",
            flush=True,
        )
        if sc > best_sc:
            best_sc, best_ep = sc, ep + 1
            best_state = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}

    # Save first to HaloOverlay/training/weights/spatial_tse.pt
    me_ckpt = ME / "weights" / "spatial_tse.pt"
    payload = {
        "state": best_state,
        "chans": list(chans),
        "n_params": int(n_params),
        "epoch": int(best_ep),
    }
    torch.save(payload, me_ckpt)
    print(f"Saved SpatialTSE -> {me_ckpt} ({me_ckpt.stat().st_size} B)", flush=True)

    # Free training objects before loading StrongEnsemble for held-out test2_binaural multi A/B
    del model, ema, mn_m, syn_tr, syn_va, val_batches
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # Evaluate DSP separate_stereo_tf vs SpatialTSE on data_test2_binaural multi (320 scenes)
    t2 = load_stereo_scene_split(ME / "data_test2_binaural")
    m_mask = t2["conds"] == "multi"
    m_stereos = [s for s, flag in zip(t2["stereos"], m_mask) if flag]
    m_gts = [g for g, flag in zip(t2["gts"], m_mask) if flag]
    m_y = t2["y"][m_mask]
    sr = int(t2["sr"])

    ens = StrongEnsembleAdapter(device=DEVICE, use_cuda_graph=True)
    tse = SpatialTSEAdapter(device=DEVICE, ckpt_path=me_ckpt, use_cuda_graph=True)

    # Latency benchmark k=1..3 for SpatialTSE
    lat_ms = {}
    x1 = np.zeros((sr, 2), dtype=np.float32)
    for k in (1, 2, 3):
        azs = [float(a) for a in np.linspace(-45.0, 45.0, k)]
        for _ in range(5):
            tse.extract_batch(x1, sr, azs)
        torch.cuda.synchronize()
        ts = []
        for _ in range(30):
            ts0 = time.perf_counter()
            tse.extract_batch(x1, sr, azs)
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - ts0) * 1000.0)
        lat_ms[f"k{k}_ms"] = round(float(np.median(ts)), 2)

    def eval_separator(sep_name: str, use_tse: bool) -> dict:
        probs = np.zeros((len(m_stereos), len(CLASSES)), dtype=np.float32)
        for i, (st, gts) in enumerate(zip(m_stereos, m_gts)):
            azs = sorted({round(float(fold_front(g["azimuth"])), 2) for g in gts})
            if len(azs) == 1:
                azs = [float(fold_front(g["azimuth"])) for g in gts]
            mixes = tse.extract_batch(st, sr, azs) if use_tse else separate_stereo_tf(st, sr, azs)
            p_branches = ens.predict_probs_batch(mixes, sr)
            probs[i] = p_branches.max(axis=0)
        return {
            "name": sep_name,
            "multi_acc": round(compute_top1(probs, m_y), 4),
            "macro_f1": round(compute_macro_f1(probs, m_y, ens.thresholds), 4),
            "multi_recall": round(compute_multi_recall(probs, m_y, np.ones(len(m_y), dtype=bool), ens.thresholds), 4),
        }

    res_dsp = eval_separator("DSP separate_stereo_tf", use_tse=False)
    res_tse = eval_separator("SpatialTSE (FiLM UNet)", use_tse=True)
    beats_dsp = (res_tse["macro_f1"] > res_dsp["macro_f1"]) or (
        res_tse["macro_f1"] >= res_dsp["macro_f1"] and res_tse["multi_recall"] > res_dsp["multi_recall"]
    )
    repo_ckpt = AN / "halo_analyzer" / "models" / "weights" / "spatial_tse.pt"
    ckpt_bytes = int(me_ckpt.stat().st_size)
    if beats_dsp and ckpt_bytes < 12 * 1024 * 1024:
        torch.save(payload, repo_ckpt)
        print(f"SpatialTSE BEAT DSP -> also saved to repo weights: {repo_ckpt} ({ckpt_bytes} B)", flush=True)
    else:
        if repo_ckpt.exists():
            repo_ckpt.unlink()
        print(f"Kept SpatialTSE in HaloOverlay/training/weights only (beats_dsp={beats_dsp}, size={ckpt_bytes} B)", flush=True)

    summary = {
        "n_params": int(n_params),
        "ckpt_bytes": ckpt_bytes,
        "latency": lat_ms,
        "dsp_test2_multi": res_dsp,
        "tse_test2_multi": res_tse,
        "beats_dsp": bool(beats_dsp),
        "saved_to_repo_weights": bool(beats_dsp and ckpt_bytes < 12 * 1024 * 1024),
    }
    (ME / "diagnosis" / "spatial_tse_ab.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
