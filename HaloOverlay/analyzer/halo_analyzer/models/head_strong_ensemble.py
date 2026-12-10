"""Strongest Tier Classifier (`head_strong_ensemble`): EAT-large (LoRA+2blks) + EfficientAT mn40_as_ext + GatedFusionHead.

Loads compact GatedFusionHead (`weights/strong_ensemble_ft.pt`, < 10 MB) and fine-tuned deltas from
`HaloOverlay/training/weights/{eat_strong_ft.pt, efficientat_mn40_ft.pt}`, running BF16 inference with
FP32 mel/fbank frontends and optional CUDA Graphs for <= 25 ms/hop on CUDA.
"""
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchaudio.transforms as AT

from .eat_backbone import (
    AttentiveTokenPool,
    EatMelFrontend,
    apply_eat_lora,
    load_eat_from_snapshot,
)
from .efficientat.model import get_model
from .efficientat.preprocess import AugmentMelSTFT

SR = 32000
EAT_SR = 16000
TARGET_SAMPLES = SR

WEIGHTS_DIR = Path(__file__).parent / "weights"
BUNDLED_HEAD = WEIGHTS_DIR / "strong_ensemble_ft.pt"
FALLBACK_DIR = Path(__file__).resolve().parents[4] / "HaloOverlay" / "training" / "weights"
FALLBACK_HEAD = FALLBACK_DIR / "heads" / "strong_ensemble_ft.pt"
HF_CACHE_DEFAULT = Path(__file__).resolve().parents[4] / "HaloOverlay" / "training" / "hf-cache"


def _find_eat_large_snapshot() -> Path:
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DEFAULT))
    hf_home = Path(os.environ["HF_HOME"])
    hub = hf_home / "hub" / "models--worstchan--EAT-large_epoch20_finetune_AS2M" / "snapshots"
    if hub.exists():
        snaps = sorted(p for p in hub.iterdir() if p.is_dir())
        if snaps:
            return snaps[0]
    from huggingface_hub import snapshot_download
    return Path(snapshot_download("worstchan/EAT-large_epoch20_finetune_AS2M"))


class StrongGatedFusionHead(nn.Module):
    def __init__(self, dim_eat: int = 1024, dim_mn40: int = 3840, dim_clap: int = 0, hidden: int = 320, n_cls: int = 16):
        super().__init__()
        self.dim_clap = int(dim_clap)
        n_branches = 3 if dim_clap > 0 else 2
        self.ln_eat = nn.LayerNorm(dim_eat)
        self.ln_mn40 = nn.LayerNorm(dim_mn40)
        self.proj_eat = nn.Sequential(nn.Linear(dim_eat, hidden), nn.GELU(), nn.Dropout(0.15))
        self.proj_mn40 = nn.Sequential(nn.Linear(dim_mn40, hidden), nn.GELU(), nn.Dropout(0.15))
        if dim_clap > 0:
            self.ln_clap = nn.LayerNorm(dim_clap)
            self.proj_clap = nn.Sequential(nn.Linear(dim_clap, hidden), nn.GELU(), nn.Dropout(0.15))
        self.gate = nn.Sequential(nn.Linear(hidden * n_branches, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, n_branches))
        self.fuse_proj = nn.Linear(hidden * n_branches, hidden)
        self.norm_mid = nn.LayerNorm(hidden)
        self.res_block = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(0.25), nn.Linear(hidden, hidden))
        self.out_norm = nn.LayerNorm(hidden)
        self.drop_out = nn.Dropout(0.2)
        self.classifier = nn.Linear(hidden, n_cls)

    def forward(self, x_eat: torch.Tensor, x_mn40: torch.Tensor, x_clap: torch.Tensor | None = None) -> torch.Tensor:
        he = self.proj_eat(self.ln_eat(x_eat))
        hm = self.proj_mn40(self.ln_mn40(x_mn40))
        feats = [he, hm]
        if self.dim_clap > 0 and x_clap is not None:
            feats.append(self.proj_clap(self.ln_clap(x_clap)))
        cat = torch.cat(feats, dim=-1)
        w = torch.softmax(self.gate(cat), dim=-1)
        gated = sum(w[:, i:i + 1] * f for i, f in enumerate(feats))
        h = self.norm_mid(gated + 0.5 * self.fuse_proj(cat))
        h = self.out_norm(h + self.res_block(h))
        return self.classifier(self.drop_out(h))


class Adapter:
    """Strongest GPU dual-backbone classifier (EAT-large LoRA+2blks + EfficientAT mn40_as_ext)."""

    name = "head_strong_ensemble (EAT-large + EfficientAT mn40_as_ext)"

    def __init__(self, device: str = "cuda", use_cuda_graph: bool = True, head_path: Path | None = None):
        self.device = torch.device(device)
        resolved = Path(head_path) if head_path is not None else (BUNDLED_HEAD if BUNDLED_HEAD.is_file() else FALLBACK_HEAD)
        if not resolved.is_file():
            raise FileNotFoundError(f"strong_ensemble_ft.pt not found at {resolved}")
        ck = torch.load(resolved, map_location="cpu", weights_only=True)
        self.classes = list(ck["classes"])
        th_map = ck.get("class_thresholds", {})
        self.recommended_thresholds = {c: float(th_map.get(c, 0.4)) for c in self.classes}
        self.thresholds = np.array([self.recommended_thresholds[c] for c in self.classes], dtype=np.float32)
        self.hybrid_weight = float(ck.get("hybrid_weight", 0.80))
        hyb_map = ck.get("hybrid_thresholds", th_map)
        self.hybrid_thresholds = {c: float(hyb_map.get(c, 0.4)) for c in self.classes}

        self.amp_dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float16
        )

        # 1. EAT-large + LoRA + AttentiveTokenPool
        snap = _find_eat_large_snapshot()
        self.eat, cfg = load_eat_from_snapshot(snap, drop_classifier_head=True)
        apply_eat_lora(self.eat, r=16, alpha=32.0, unfreeze_last_blocks=2)
        self.eat_pool = AttentiveTokenPool(int(cfg.embed_dim))
        eat_ft = FALLBACK_DIR / "eat_strong_ft.pt"
        if eat_ft.is_file():
            ed = torch.load(eat_ft, map_location="cpu", weights_only=True)["delta_state"]
            eat_sd = {k.removeprefix("eat."): v for k, v in ed.items() if k.startswith("eat.")}
            pool_sd = {k.removeprefix("pool."): v for k, v in ed.items() if k.startswith("pool.")}
            self.eat.load_state_dict(eat_sd, strict=False)
            self.eat_pool.load_state_dict(pool_sd, strict=True)
        self.eat.to(self.device).eval().requires_grad_(False)
        self.eat_pool.to(self.device).eval().requires_grad_(False)
        self.eat_fe = EatMelFrontend(target_patch_mult=16).to(self.device).eval().requires_grad_(False)
        self.res_16k = AT.Resample(SR, EAT_SR).to(self.device)

        # 2. EfficientAT mn40_as_ext
        self.mn = get_model(width_mult=4.0, pretrained_name="mn40_as_ext")
        mn_ft = FALLBACK_DIR / "efficientat_mn40_ft.pt"
        if mn_ft.is_file():
            md = torch.load(mn_ft, map_location="cpu", weights_only=True)["delta_state"]
            mn_sd = {k.removeprefix("mn."): v for k, v in md.items() if k.startswith("mn.")}
            self.mn.load_state_dict(mn_sd, strict=False)
        self.mn.to(self.device).eval().requires_grad_(False)
        self.mn_mel = AugmentMelSTFT(n_mels=128, sr=SR, win_length=800, hopsize=320).to(self.device).eval().requires_grad_(False)

        # 3. Compact GatedFusionHead
        self.head = StrongGatedFusionHead(
            dim_eat=int(ck.get("dim_eat", 1024)),
            dim_mn40=int(ck.get("dim_mn40", 3840)),
            dim_clap=int(ck.get("dim_clap", 0)),
            hidden=int(ck.get("hidden", 320)),
            n_cls=len(self.classes),
        )
        self.head.load_state_dict(ck["state"])
        self.head.to(self.device).eval().requires_grad_(False)

        self._resamplers: dict[int, AT.Resample] = {}
        self._graphs: dict[int, tuple] = {}
        if self.device.type == "cuda" and use_cuda_graph:
            self._init_cuda_graphs()

    def _init_cuda_graphs(self) -> None:
        try:
            with torch.no_grad():
                probe_m = self.mn_mel(torch.zeros((1, TARGET_SAMPLES), device=self.device)).unsqueeze(1)
                probe_e = self.eat_fe(torch.zeros((1, EAT_SR), device=self.device))
            mh, mt = int(probe_m.shape[2]), int(probe_m.shape[3])
            et, ef = int(probe_e.shape[2]), int(probe_e.shape[3])
            for k in (1, 2, 3, 4):
                s_mel_e = torch.zeros((k, 1, et, ef), dtype=torch.float32, device=self.device)
                s_mel_m = torch.zeros((k, 1, mh, mt), dtype=torch.float32, device=self.device)
                s_out = torch.zeros((k, len(self.classes)), dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    for _ in range(3):
                        with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                            fe = self.eat_pool(self.eat.extract_features(s_mel_e).float())
                            _, fm = self.mn(s_mel_m)
                        s_out.copy_(torch.sigmoid(self.head(fe.float(), fm.float())))
                    torch.cuda.synchronize(self.device)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                            fe = self.eat_pool(self.eat.extract_features(s_mel_e).float())
                            _, fm = self.mn(s_mel_m)
                        s_out.copy_(torch.sigmoid(self.head(fe.float(), fm.float())))
                self._graphs[k] = (g, s_mel_e, s_mel_m, s_out)
        except Exception:
            self._graphs.clear()

    def _prep_32k(self, audio, sr: int) -> torch.Tensor:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        elif arr.ndim != 1:
            raise ValueError(f"expected 1D or 2D audio, got shape {arr.shape}")
        x = torch.from_numpy(np.ascontiguousarray(arr))[None].to(self.device)
        if sr != SR:
            r = self._resamplers.get(sr)
            if r is None:
                r = AT.Resample(sr, SR).to(self.device)
                self._resamplers[sr] = r
            x = r(x)
        if x.shape[-1] < TARGET_SAMPLES:
            x = torch.nn.functional.pad(x, (0, TARGET_SAMPLES - x.shape[-1]))
        elif x.shape[-1] > TARGET_SAMPLES:
            x = x[:, -TARGET_SAMPLES:]
        return x

    def _format(self, p: np.ndarray) -> list[dict]:
        order = np.argsort(-p)
        picks = [int(order[0])] + [int(i) for i in order[1:3] if p[i] >= self.thresholds[i]]
        scores = {c: float(v) for c, v in zip(self.classes, p)}
        return [{"class": self.classes[i], "scores": scores, "azimuth": None, "distance": None} for i in picks]

    @torch.no_grad()
    def predict_probs_batch(self, audios, sr: int) -> np.ndarray:
        if not audios:
            return np.zeros((0, len(self.classes)), dtype=np.float32)
        b32 = torch.cat([self._prep_32k(a, sr) for a in audios], dim=0)
        b16 = self.res_16k(b32)
        mel_e = self.eat_fe(b16)
        mel_m = self.mn_mel(b32).unsqueeze(1)
        k = b32.shape[0]
        if k in self._graphs:
            g, s_me, s_mm, s_out = self._graphs[k]
            if tuple(mel_e.shape) == tuple(s_me.shape) and tuple(mel_m.shape) == tuple(s_mm.shape):
                s_me.copy_(mel_e)
                s_mm.copy_(mel_m)
                g.replay()
                return s_out.cpu().numpy()
        ctx = torch.amp.autocast("cuda", dtype=self.amp_dtype) if self.device.type == "cuda" else nullcontext()
        with ctx:
            fe = self.eat_pool(self.eat.extract_features(mel_e).float())
            _, fm = self.mn(mel_m)
        return torch.sigmoid(self.head(fe.float(), fm.float())).cpu().numpy()

    @torch.no_grad()
    def predict_batch(self, audios, sr: int) -> list[list[dict]]:
        return [self._format(p) for p in self.predict_probs_batch(audios, sr)]

    @torch.no_grad()
    def predict(self, audio, sr: int) -> list[dict]:
        return self.predict_batch([audio], sr)[0]
