"""Exp D: Combine fine-tuned EfficientAT mn10 (eat_ft) + fine-tuned CLAP larger_general (clap_ft).

Evaluates:
  - D1: Calibrated logit/probability ensemble of eat_ft + clap_ft (blend weight & per-class thresholds tuned ONLY on data_val)
  - D2: GatedFusionHead trained on (clap_ft, eat_ft) embeddings from data_train + collect_train clean45
Also tests CUDAGraph acceleration on both backbones for < 25 ms/hop latency and < 2.5 GB VRAM.

Saves compact ensemble head/metadata (< 15 MB) to:
  HaloOverlay/training/weights/heads/gpu_ensemble_ft.pt
  HaloOverlay/analyzer/halo_analyzer/models/weights/gpu_ensemble_ft.pt
"""
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as AT

ROOT = Path(__file__).resolve().parents[3]
ME = ROOT / "HaloOverlay" / "training"
AN = ROOT / "HaloOverlay" / "analyzer"
os.environ.setdefault("HF_HOME", str(ME / "hf-cache"))

sys.path.insert(0, str(AN))
sys.path.insert(0, str(ME))
sys.path.insert(0, str(ME / "diagnosis"))

from adapters._common import CLASSES  # noqa: E402
from eval_gpu_classifier import (  # noqa: E402
    _score_from_probs,
    calibrate_class_thresholds,
    compute_macro_f1,
    compute_top1,
    format_summary_row,
    load_all_eval_datasets,
)
from halo_analyzer.models.efficientat.model import get_model  # noqa: E402
from halo_analyzer.models.efficientat.preprocess import AugmentMelSTFT  # noqa: E402
from halo_analyzer.models.head_clap_general_game import _load_clap, head_model as clap_head_model  # noqa: E402
from train_gpu_clap_ft import ClapGpuFrontend, preload_48k_collect_train, preload_48k_split  # noqa: E402
from train_gpu_eat_ft import make_head as eat_head_model  # noqa: E402
from train_gpu_fusion import GatedFusionHead, focal_bce_loss  # noqa: E402

N_CLASSES = len(CLASSES)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CACHE_DIR = ME / "diagnosis" / "game_feats"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


class DualFTModels:
    def __init__(self, device: str = DEVICE, use_cuda_graph: bool = True):
        from transformers import ClapModel, ClapProcessor

        self.device = torch.device(device)
        # Load fine-tuned EfficientAT mn10
        ck_eat = torch.load(ME / "weights" / "efficientat_mn10_ft.pt", map_location="cpu", weights_only=True)
        self.eat = get_model(width_mult=1.0, pretrained_name="mn10_as")
        self.eat.load_state_dict(ck_eat["backbone_state"])
        self.eat = self.eat.to(self.device).eval().requires_grad_(False)
        self.eat_mel = AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320).to(self.device).eval().requires_grad_(False)
        self.eat_head = eat_head_model(ck_eat["dim"], N_CLASSES)
        self.eat_head.load_state_dict(ck_eat["head_state"])
        self.eat_head = self.eat_head.to(self.device).eval().requires_grad_(False)

        # Load fine-tuned CLAP larger_general
        ck_clap = torch.load(ME / "weights" / "clap_general_ft.pt", map_location="cpu", weights_only=True)
        proc, clap = _load_clap(ClapModel, ClapProcessor)
        self.clap_fe = ClapGpuFrontend(proc.feature_extractor.mel_filters_slaney).to(self.device).eval().requires_grad_(False)
        self.clap_head = clap_head_model(ck_clap["dim"], N_CLASSES)
        trainable = nn.ModuleList([
            clap.audio_model.audio_encoder.layers[2],
            clap.audio_model.audio_encoder.layers[3],
            clap.audio_model.audio_encoder.norm,
            clap.audio_projection,
            self.clap_head,
        ])
        trainable.load_state_dict(ck_clap["trainable_state"])
        self.clap = clap.to(self.device).eval().requires_grad_(False)
        self.clap_head = self.clap_head.to(self.device).eval().requires_grad_(False)

        self._res32: dict[int, AT.Resample] = {}
        self._res48: dict[int, AT.Resample] = {}
        self._eat_graphs: dict[int, tuple] = {}
        self._clap_graphs: dict[int, tuple] = {}
        self.amp_clap = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        if self.device.type == "cuda" and use_cuda_graph:
            self._init_graphs()

    def _init_graphs(self) -> None:
        # Capture EAT FP16 CUDA Graphs for k=1,2,3
        try:
            self.eat.half()
            for k in (1, 2, 3):
                s_in = torch.zeros((k, 1, 128, 1000), dtype=torch.float16, device=self.device)
                s_feat = torch.zeros((k, 960), dtype=torch.float32, device=self.device)
                s_lg = torch.zeros((k, N_CLASSES), dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    for _ in range(3):
                        _, feat = self.eat(s_in)
                        s_feat.copy_(feat.float())
                        s_lg.copy_(self.eat_head(s_feat))
                    torch.cuda.synchronize(self.device)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        _, feat = self.eat(s_in)
                        s_feat.copy_(feat.float())
                        s_lg.copy_(self.eat_head(s_feat))
                self._eat_graphs[k] = (g, s_in, s_feat, s_lg)
        except Exception as e:
            print(f"EAT CUDAGraph disabled: {e}", flush=True)
            self._eat_graphs.clear()
            self.eat.float()

        # Attempt CLAP BF16 CUDA Graphs for k=1,2,3 (static 1001x64 mel, is_longer=False)
        try:
            for k in (1, 2, 3):
                s_in = torch.zeros((k, 1, 1001, 64), dtype=torch.float32, device=self.device)
                s_il = torch.zeros((k, 1), dtype=torch.bool, device=self.device)
                s_emb = torch.zeros((k, 512), dtype=torch.float32, device=self.device)
                s_lg = torch.zeros((k, N_CLASSES), dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    for _ in range(3):
                        with torch.amp.autocast("cuda", dtype=self.amp_clap, enabled=(self.amp_clap == torch.bfloat16)):
                            out = self.clap.get_audio_features(input_features=s_in, is_longer=s_il)
                            emb = F.normalize((out if torch.is_tensor(out) else out.pooler_output).float(), dim=-1)
                        s_emb.copy_(emb)
                        s_lg.copy_(self.clap_head(s_emb))
                    torch.cuda.synchronize(self.device)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        with torch.amp.autocast("cuda", dtype=self.amp_clap, enabled=(self.amp_clap == torch.bfloat16)):
                            out = self.clap.get_audio_features(input_features=s_in, is_longer=s_il)
                            emb = F.normalize((out if torch.is_tensor(out) else out.pooler_output).float(), dim=-1)
                        s_emb.copy_(emb)
                        s_lg.copy_(self.clap_head(s_emb))
                self._clap_graphs[k] = (g, s_in, s_il, s_emb, s_lg)
        except Exception as e:
            print(f"CLAP CUDAGraph disabled (fallback eager BF16): {e}", flush=True)
            self._clap_graphs.clear()

    def _prep_pair(self, audios: list[np.ndarray], sr: int) -> tuple[torch.Tensor, torch.Tensor]:
        t32, t48 = [], []
        for a in audios:
            arr = np.asarray(a, dtype=np.float32)
            if arr.ndim == 2:
                arr = arr.mean(axis=1)
            t = torch.from_numpy(np.ascontiguousarray(arr)).to(self.device)
            if sr != 32000:
                r32 = self._res32.get(sr)
                if r32 is None:
                    r32 = AT.Resample(sr, 32000).to(self.device)
                    self._res32[sr] = r32
                w32 = r32(t[None])[0]
            else:
                w32 = t
            t32.append(F.pad(w32, (0, max(0, 10 * 32000 - w32.shape[0]))))
            if sr != 48000:
                r48 = self._res48.get(sr)
                if r48 is None:
                    r48 = AT.Resample(sr, 48000).to(self.device)
                    self._res48[sr] = r48
                w48 = r48(t[None])[0]
            else:
                w48 = t
            t48.append(w48)
        b32 = torch.stack(t32, dim=0)
        max48 = max(x.shape[0] for x in t48)
        b48 = torch.stack([F.pad(x, (0, max48 - x.shape[0])) for x in t48], dim=0)
        return b32, b48

    @torch.no_grad()
    def forward_batch(self, audios: list[np.ndarray], sr: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b32, b48 = self._prep_pair(audios, sr)
        mel_eat = self.eat_mel(b32).unsqueeze(1)
        feat_c, il_c = self.clap_fe(b48)
        k = mel_eat.shape[0]

        if k in self._eat_graphs and mel_eat.shape[2:] == (128, 1000):
            g, s_in, s_feat, s_lg = self._eat_graphs[k]
            s_in.copy_(mel_eat.half())
            g.replay()
            f_eat, lg_eat = s_feat.clone(), s_lg.clone()
        else:
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
                _, fe = self.eat(mel_eat if not self._eat_graphs else mel_eat.half())
            f_eat = fe.float()
            lg_eat = self.eat_head(f_eat)

        if k in self._clap_graphs and not bool(il_c.any().item()):
            g, s_in, s_il, s_emb, s_lg = self._clap_graphs[k]
            s_in.copy_(feat_c)
            s_il.copy_(il_c)
            g.replay()
            f_clap, lg_clap = s_emb.clone(), s_lg.clone()
        else:
            with torch.amp.autocast("cuda", dtype=self.amp_clap, enabled=(self.device.type == "cuda" and self.amp_clap == torch.bfloat16)):
                out = self.clap.get_audio_features(input_features=feat_c, is_longer=il_c)
                f_clap = F.normalize((out if torch.is_tensor(out) else out.pooler_output).float(), dim=-1)
            lg_clap = self.clap_head(f_clap)

        return f_clap, lg_clap, f_eat, lg_eat


def collect_outputs(models: DualFTModels, audios: list[np.ndarray], sr: int, bs: int = 32):
    fc, lc, fe, le = [], [], [], []
    for i in range(0, len(audios), bs):
        a, b, c, d = models.forward_batch(audios[i:i + bs], sr)
        fc.append(a.cpu().numpy())
        lc.append(b.cpu().numpy())
        fe.append(c.cpu().numpy())
        le.append(d.cpu().numpy())
    return np.concatenate(fc), np.concatenate(lc), np.concatenate(fe), np.concatenate(le)


def bench_dual(models: DualFTModels, fusion_head: nn.Module | None = None) -> dict:
    rng = np.random.default_rng(123)
    c1 = rng.normal(0, 0.2, 48000).astype(np.float32)
    c3 = [rng.normal(0, 0.2, 48000).astype(np.float32) for _ in range(3)]

    def run_one(batch):
        fc, lc, fe, le = models.forward_batch(batch, 48000)
        if fusion_head is not None:
            return torch.sigmoid(fusion_head(fc, fe))
        return torch.sigmoid(0.75 * lc + 0.25 * le)

    for _ in range(5):
        run_one([c1])
        run_one(c3)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    n = 40
    t0 = time.perf_counter()
    for _ in range(n):
        run_one([c1])
    torch.cuda.synchronize()
    k1 = (time.perf_counter() - t0) / n * 1000.0
    t0 = time.perf_counter()
    for _ in range(n):
        run_one(c3)
    torch.cuda.synchronize()
    k3 = (time.perf_counter() - t0) / n * 1000.0
    vram = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return {"cuda_k1_ms": k1, "cuda_k3_ms": k3, "vram_mb": vram}


def extract_train_ft_embs(models: DualFTModels):
    cache = CACHE_DIR / "gpu_ft_embs_tr_v1.npz"
    if cache.exists():
        z = np.load(cache)
        return z["xc"], z["xe"], z["y"]

    pub_w, pub_y = preload_48k_split("data_train")
    col_w, col_y = preload_48k_collect_train()
    rng = np.random.default_rng(0)

    audios, ys = [], []
    for idx in range(len(pub_w)):
        w = pub_w[idx].astype(np.float32)
        for j in range(3):
            off = 0.0 if j == 0 else float(rng.uniform(-0.30, 0.30))
            a0 = max(0, min(len(w) - 48000, int(round((0.40 + off) * 48000))))
            audios.append(w[a0:a0 + 48000])
            ys.append(pub_y[idx])
    for idx in range(len(col_w)):
        w = col_w[idx].astype(np.float32)
        for j in range(10):
            off = 0.0 if j == 0 else float(rng.uniform(-0.20, 0.35))
            a0 = max(0, min(len(w) - 48000, int(round((0.25 + off) * 48000))))
            audios.append(w[a0:a0 + 48000])
            ys.append(col_y[idx])

    xc_list, xe_list = [], []
    for i in range(0, len(audios), 48):
        fc, _, fe, _ = models.forward_batch(audios[i:i + 48], 48000)
        xc_list.append(fc.cpu().numpy().astype(np.float16))
        xe_list.append(fe.cpu().numpy().astype(np.float16))
    xc = np.concatenate(xc_list, axis=0)
    xe = np.concatenate(xe_list, axis=0)
    Y = np.stack(ys)
    np.savez(cache, xc=xc, xe=xe, y=Y)
    return xc, xe, Y


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def main():
    models = DualFTModels(DEVICE, use_cuda_graph=True)
    print(f"Graphs active -> EAT: {set(models._eat_graphs)}, CLAP: {set(models._clap_graphs)}", flush=True)

    datasets = load_all_eval_datasets()
    eval_cache = {}
    for k in ("data_val", "data_test2_binaural", "data_test2_pan", "data_test2_sadie"):
        eval_cache[k] = collect_outputs(models, datasets[k]["audios"], datasets[k]["sr"])
    ct = datasets["collect_test"]
    eval_cache["col_1s"] = collect_outputs(models, ct["clips_1s"], ct["sr"])
    eval_cache["col_025s"] = collect_outputs(models, ct["clips_025s"], ct["sr"])

    lat_blend = bench_dual(models, fusion_head=None)

    # D1: Search logit blend weight w_clap on data_val ONLY
    _, lc_va, _, le_va = eval_cache["data_val"]
    y_va = datasets["data_val"]["y"]
    best_w, best_sc = 0.5, -1.0
    for w in np.linspace(0.0, 1.0, 21):
        p = sigmoid_np(w * lc_va + (1.0 - w) * le_va)
        sc = 0.5 * compute_top1(p, y_va) + 0.5 * compute_macro_f1(p, y_va)
        if sc > best_sc:
            best_sc, best_w = sc, float(w)
    print(f"D1 best val logit blend w_clap={best_w:.2f} (score={best_sc:.4f})", flush=True)

    def blend_probs(key: str) -> np.ndarray:
        _, lc, _, le = eval_cache[key]
        return sigmoid_np(best_w * lc + (1.0 - best_w) * le)

    p_va_d1 = blend_probs("data_val")
    cal_th_d1 = calibrate_class_thresholds(p_va_d1, y_va)
    p_splits_d1 = {k: blend_probs(k) for k in ("data_test2_binaural", "data_test2_pan", "data_test2_sadie")}
    p1_d1, p025_d1 = blend_probs("col_1s"), blend_probs("col_025s")
    r_d1 = _score_from_probs("ensemble_ft_blend", p_va_d1, p_splits_d1, p1_d1, p025_d1, datasets, lat_blend, 0.4)
    r_d1_cal = _score_from_probs(
        "ensemble_ft_blend_cal", p_va_d1, p_splits_d1, p1_d1, p025_d1, datasets, lat_blend, cal_th_d1,
        [round(float(x), 3) for x in cal_th_d1],
    )
    print(format_summary_row(r_d1), flush=True)
    print(format_summary_row(r_d1_cal), flush=True)
    print(f"  D1 per-class collect_test 1.0s: { {k: round(v, 3) for k, v in r_d1['collect_per_class_1s'].items()} }", flush=True)

    # D2: Train GatedFusionHead on (clap_ft, eat_ft) embeddings
    xc_tr, xe_tr, y_tr = extract_train_ft_embs(models)
    fc_va, _, fe_va, _ = eval_cache["data_val"]

    torch.manual_seed(0)
    np_rng = np.random.default_rng(0)
    fhead = GatedFusionHead(512, 960, hidden=384).to(DEVICE)
    ema = copy.deepcopy(fhead).eval().requires_grad_(False)
    opt = torch.optim.AdamW(fhead.parameters(), lr=5e-4, weight_decay=2e-2)
    epochs = 60
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pos = torch.tensor(y_tr.mean(0), device=DEVICE)
    pos_weight = ((1.0 - pos) / pos.clamp(min=1e-3)).sqrt()

    Xc_t = torch.tensor(xc_tr, dtype=torch.float32, device=DEVICE)
    Xe_t = torch.tensor(xe_tr, dtype=torch.float32, device=DEVICE)
    Y_t = torch.tensor(y_tr, dtype=torch.float32, device=DEVICE)
    Xc_v = torch.tensor(fc_va, dtype=torch.float32, device=DEVICE)
    Xe_v = torch.tensor(fe_va, dtype=torch.float32, device=DEVICE)

    best_fsc, best_ep, best_fstate = -1.0, -1, None
    for ep in range(epochs):
        fhead.train()
        perm = torch.randperm(len(Y_t), device=DEVICE)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            xbc, xbe, yb = Xc_t[b], Xe_t[b], Y_t[b]
            if np_rng.random() < 0.5:
                lam = float(np_rng.beta(0.4, 0.4))
                idx2 = torch.randperm(len(b), device=DEVICE)
                xbc = F.normalize(lam * xbc + (1.0 - lam) * xbc[idx2], dim=-1)
                xbe = lam * xbe + (1.0 - lam) * xbe[idx2]
                yb = torch.maximum(yb, yb[idx2]) if 0.25 < lam < 0.75 else (lam * yb + (1.0 - lam) * yb[idx2])
            opt.zero_grad()
            loss = focal_bce_loss(fhead(xbc, xbe), yb, pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fhead.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), fhead.parameters()):
                    pe.mul_(0.995).add_(pn, alpha=0.005)
        sched.step()
        ema.eval()
        with torch.no_grad():
            pv = torch.sigmoid(ema(Xc_v, Xe_v)).cpu().numpy()
        sc = 0.5 * compute_top1(pv, y_va) + 0.5 * compute_macro_f1(pv, y_va)
        if sc > best_fsc:
            best_fsc, best_ep = sc, ep
            best_fstate = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}

    fhead.load_state_dict(best_fstate)
    fhead.eval()
    print(f"D2 FusionFT best val (ep={best_ep}): score={best_fsc:.4f}", flush=True)

    @torch.no_grad()
    def fuse_probs(key: str) -> np.ndarray:
        fc, _, fe, _ = eval_cache[key]
        outs = []
        for i in range(0, len(fc), 256):
            outs.append(torch.sigmoid(fhead(torch.tensor(fc[i:i + 256], device=DEVICE), torch.tensor(fe[i:i + 256], device=DEVICE))).cpu().numpy())
        return np.concatenate(outs, axis=0)

    lat_fuse = bench_dual(models, fusion_head=fhead)
    p_va_d2 = fuse_probs("data_val")
    cal_th_d2 = calibrate_class_thresholds(p_va_d2, y_va)
    p_splits_d2 = {k: fuse_probs(k) for k in ("data_test2_binaural", "data_test2_pan", "data_test2_sadie")}
    p1_d2, p025_d2 = fuse_probs("col_1s"), fuse_probs("col_025s")
    r_d2 = _score_from_probs("fusion_ft_mlp", p_va_d2, p_splits_d2, p1_d2, p025_d2, datasets, lat_fuse, 0.4)
    r_d2_cal = _score_from_probs(
        "fusion_ft_mlp_cal", p_va_d2, p_splits_d2, p1_d2, p025_d2, datasets, lat_fuse, cal_th_d2,
        [round(float(x), 3) for x in cal_th_d2],
    )
    print(format_summary_row(r_d2), flush=True)
    print(format_summary_row(r_d2_cal), flush=True)
    print(f"  D2 per-class collect_test 1.0s: { {k: round(v, 3) for k, v in r_d2['collect_per_class_1s'].items()} }", flush=True)

    # Pick winner strictly on data_val calibrated (0.5*top1 + 0.5*macro_f1)
    d1_val_score = 0.5 * r_d1_cal["val_top1"] + 0.5 * r_d1_cal["val_macro_f1"]
    d2_val_score = 0.5 * r_d2_cal["val_top1"] + 0.5 * r_d2_cal["val_macro_f1"]
    winner_mode = "fusion" if d2_val_score > d1_val_score else "blend"
    win_cal_ths = cal_th_d2 if winner_mode == "fusion" else cal_th_d1
    print(f"WINNER MODE on data_val: {winner_mode} (D1={d1_val_score:.4f} vs D2={d2_val_score:.4f})", flush=True)

    payload = {
        "mode": winner_mode,
        "w_clap": best_w,
        "fusion_state": best_fstate,
        "hidden": 384,
        "classes": CLASSES,
        "class_thresholds": {c: float(t) for c, t in zip(CLASSES, win_cal_ths)},
        "d1_val_score": d1_val_score,
        "d2_val_score": d2_val_score,
    }
    me_out = ME / "weights" / "heads" / "gpu_ensemble_ft.pt"
    an_out = AN / "halo_analyzer" / "models" / "weights" / "gpu_ensemble_ft.pt"
    torch.save(payload, me_out)
    torch.save(payload, an_out)
    print(f"Saved ensemble head: {an_out} ({an_out.stat().st_size} B)", flush=True)

    (ME / "diagnosis" / "gpu_exp_d_ensemble.json").write_text(
        json.dumps([r_d1, r_d1_cal, r_d2, r_d2_cal], indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
