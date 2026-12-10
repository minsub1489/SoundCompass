"""2026 Frame-Level Stereo SELD v2 (`frame_stereo_seld_v2`).

Upgrades over v1 (`frame_stereo_seld.py`):
  - Branch 1: Frozen-BN EfficientAT `mn40_as_ext` (`efficientat_mn40_ft.pt` backbone + semantic head)
              with mid-stage (idx 10, 320 ch) + final (3840 ch) attentive frequency pooling
  - Branch 2: 6-ch stereo spatial-acoustic STFT features (`StereoSpatialExtractor`) + FDY-ResNet
  - Temporal Neck: Residual 2-layer BiGRU + 2-layer fused-SDPA Multi-Head Self-Attention (`_MHSABlock`)
  - CUDA Graphs (`k=1..3`), `causal_frames` slicing, single-gate SAD + `-66 dBFS` silence guard.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as AT

from .efficientat.model import get_model
from .efficientat.preprocess import AugmentMelSTFT
from .frame_stereo_seld import (
    N_FRAMES,
    SR,
    TARGET_SAMPLES,
    StereoSpatialExtractor,
    _SpatialResBlock,
)

BUNDLED_CKPT = Path(__file__).parent / "weights" / "frame_stereo_seld_v2.pt"
FALLBACK_CKPT = Path(__file__).resolve().parents[4] / "HaloOverlay" / "training" / "weights" / "frame_stereo_seld_v2.pt"


class _MHSABlock(nn.Module):
    """Pre-norm Multi-Head Self-Attention + GELU FFN using fused `F.scaled_dot_product_attention`."""

    def __init__(self, dim: int = 384, n_heads: int = 6, ffn_mult: int = 2, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.drop = float(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_mult, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = F.scaled_dot_product_attention(q, k, v, dropout_p=(self.drop if self.training else 0.0))
        att = att.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.proj(att)
        return x + self.ffn(self.norm2(x))


class FrameStereoSELDV2(nn.Module):
    """Dual-branch Stereo SELD v2 (Frozen-BN mn40_as_ext + 6ch FDY-ResNet + BiGRU + 2-layer SDPA MHSA)."""

    def __init__(self, classes: list[str], use_pretrained_mn40: bool = True):
        super().__init__()
        self.classes = list(classes)
        n_cls = len(self.classes)

        # Branch 1: EfficientAT mn40_as_ext semantic + mid-level frame features
        self.mn_mel = AugmentMelSTFT(n_mels=128, sr=SR, win_length=800, hopsize=320)
        self.mn = get_model(width_mult=4.0, pretrained_name=("mn40_as_ext" if use_pretrained_mn40 else None))
        self.b1_attn_pool = nn.Conv2d(3840, 1, kernel_size=1)
        self.b1_mid_pool = nn.Conv2d(320, 1, kernel_size=1)
        self.b1_proj = nn.Sequential(
            nn.Conv1d(3840 + 320, 384, kernel_size=3, padding=1),
            nn.GroupNorm(8, 384),
            nn.GELU(),
        )
        self.sem_head = nn.Sequential(
            nn.LayerNorm(3840),
            nn.Dropout(0.2),
            nn.Linear(3840, 384),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(384, n_cls),
        )

        # Branch 2: 6-ch stereo spatial-acoustic ResNet + FDY-Conv
        self.spatial_ext = StereoSpatialExtractor(sr=SR)
        self.b2_stem = nn.Sequential(
            nn.Conv2d(6, 48, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
        )
        self.b2_s2 = _SpatialResBlock(48, 96, stride=(2, 2), use_fdy=True)
        self.b2_s3 = _SpatialResBlock(96, 160, stride=(2, 1), use_fdy=True)
        self.b2_s4 = _SpatialResBlock(160, 256, stride=(4, 2), use_fdy=False)

        # Temporal Fusion Neck (T=20, 50 ms/frame): Residual BiGRU + 2-layer SDPA MHSA
        self.fuse_proj = nn.Sequential(
            nn.Linear(384 + 256, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.bigru = nn.GRU(384, 192, num_layers=2, batch_first=True, dropout=0.15, bidirectional=True)
        self.gru_norm = nn.LayerNorm(384)
        self.mhsa_layers = nn.ModuleList([_MHSABlock(384, n_heads=6, ffn_mult=2, dropout=0.1) for _ in range(2)])

        self.sed_head = nn.Sequential(nn.Linear(384, 256), nn.GELU(), nn.Dropout(0.15), nn.Linear(256, n_cls))
        self.sad_head = nn.Sequential(nn.Linear(384, 64), nn.GELU(), nn.Linear(64, 1))
        self.accdoa_head = nn.Sequential(nn.Linear(384, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, n_cls * 3))

    def freeze_mn_bn(self) -> None:
        for m in self.mn.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
                m.requires_grad_(False)

    def _forward_branch1(self, mono: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            mel = self.mn_mel(mono.float()).unsqueeze(1)
        h = mel.to(next(self.mn.parameters()).dtype)
        h10 = None
        for idx, block in enumerate(self.mn.features):
            h = block(h)
            if idx == 10:
                h10 = h
        w16 = torch.softmax(self.b1_attn_pool(h), dim=2)
        f16 = (h * w16).sum(dim=2)
        f16_up = F.interpolate(f16, size=N_FRAMES, mode="linear", align_corners=False)

        w10 = torch.softmax(self.b1_mid_pool(h10), dim=2)
        f10 = (h10 * w10).sum(dim=2)
        f10_up = F.interpolate(f10, size=N_FRAMES, mode="linear", align_corners=False)

        b1 = self.b1_proj(torch.cat([f16_up, f10_up], dim=1))
        return b1.transpose(1, 2), h.mean(dim=(2, 3))

    def _forward_branch2(self, stereo: torch.Tensor) -> torch.Tensor:
        feat = self.spatial_ext(stereo)
        h = self.b2_stem(feat.to(next(self.b2_stem.parameters()).dtype))
        h = self.b2_s2(h)
        h = self.b2_s3(h)
        h = self.b2_s4(h).mean(dim=2)
        h_up = F.interpolate(h, size=N_FRAMES, mode="linear", align_corners=False)
        return h_up.transpose(1, 2)

    def forward(self, stereo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """stereo: (B, 2, 32000) -> sed_logits (B, 20, C), sad_logits (B, 20, 1), accdoa (B, 20, C, 3)."""
        mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
        b1, h_pool = self._forward_branch1(mono)
        b2 = self._forward_branch2(stereo)

        x = self.fuse_proj(torch.cat([b1, b2], dim=-1))
        g, _ = self.bigru(x)
        x = self.gru_norm(x + g)
        for blk in self.mhsa_layers:
            x = blk(x)

        sad_logits = self.sad_head(x)
        sed_logits = 1.5 * torch.tanh(self.sed_head(x)) + self.sem_head(h_pool).unsqueeze(1)
        raw_sp = self.accdoa_head(x).view(stereo.shape[0], N_FRAMES, len(self.classes), 3)
        az_x = torch.sigmoid(raw_sp[..., 0])
        az_y = torch.tanh(raw_sp[..., 1])
        dist_m = torch.exp(raw_sp[..., 2].clamp(-0.5, 3.8)).clamp(1.0, 40.0)
        accdoa = torch.stack([az_x, az_y, dist_m], dim=-1)
        return sed_logits, sad_logits, accdoa


def resolve_ckpt(ckpt_path: Path | None = None) -> Path:
    if ckpt_path is not None:
        p = Path(ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(f"FrameStereoSELDV2 checkpoint not found: {p}")
        return p
    for cand in (BUNDLED_CKPT, FALLBACK_CKPT):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Missing frame_stereo_seld_v2.pt; checked {BUNDLED_CKPT} and {FALLBACK_CKPT}")


class Adapter:
    """Unified Stereo Frame-Level SELD v2 adapter (--classifier & --spatial)."""

    name = "frame_stereo_seld_v2 (2026 mn40_as_ext + 2-layer MHSA 50ms SELD)"

    def __init__(
        self,
        device: str = "cuda",
        ckpt_path: Path | None = None,
        use_cuda_graph: bool = True,
        sad_threshold: float | None = None,
        causal_frames: int = 0,
    ):
        self.device = torch.device(device)
        self.causal_frames = max(0, int(causal_frames))
        resolved = resolve_ckpt(ckpt_path)
        ck = torch.load(resolved, map_location="cpu", weights_only=True)
        self.classes = list(ck["classes"])
        self.model = FrameStereoSELDV2(self.classes, use_pretrained_mn40=False)
        self.model.load_state_dict(ck["state"])
        self.model.to(self.device).eval().requires_grad_(False)
        self.model.freeze_mn_bn()

        th_map = ck.get("class_thresholds", {})
        self.recommended_thresholds = {c: float(th_map.get(c, 0.4)) for c in self.classes}
        self.thresholds = np.array([self.recommended_thresholds[c] for c in self.classes], dtype=np.float32)
        self.sad_threshold = float(sad_threshold if sad_threshold is not None else ck.get("sad_threshold", 0.35))
        self.hybrid_weight = float(ck.get("hybrid_weight", 0.72))
        hyb_th = ck.get("hybrid_thresholds", {})
        self.hybrid_thresholds = {c: float(hyb_th.get(c, self.recommended_thresholds[c])) for c in self.classes}

        self._resamplers: dict[int, AT.Resample] = {}
        self._graphs: dict[int, tuple] = {}
        self.amp_dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        if self.device.type == "cuda" and use_cuda_graph:
            self._init_cuda_graphs()

    def set_causal_frames(self, n: int) -> None:
        self.causal_frames = max(0, int(n))

    def _init_cuda_graphs(self) -> None:
        try:
            for k in (1, 2, 3):
                s_in = torch.zeros((k, 2, TARGET_SAMPLES), dtype=torch.float32, device=self.device)
                s_sed = torch.zeros((k, N_FRAMES, len(self.classes)), dtype=torch.float32, device=self.device)
                s_sad = torch.zeros((k, N_FRAMES, 1), dtype=torch.float32, device=self.device)
                s_acc = torch.zeros((k, N_FRAMES, len(self.classes), 3), dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    for _ in range(3):
                        with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                            sed, sad, acc = self.model(s_in)
                        s_sed.copy_(sed.float())
                        s_sad.copy_(sad.float())
                        s_acc.copy_(acc.float())
                    torch.cuda.synchronize(self.device)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                            sed, sad, acc = self.model(s_in)
                        s_sed.copy_(sed.float())
                        s_sad.copy_(sad.float())
                        s_acc.copy_(acc.float())
                self._graphs[k] = (g, s_in, s_sed, s_sad, s_acc)
        except Exception:
            self._graphs.clear()

    def _to_stereo_32k(self, audio, sr: int) -> torch.Tensor:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.repeat(arr[:, None], 2, axis=1)
        elif arr.ndim == 2:
            if arr.shape[1] == 1:
                arr = np.repeat(arr, 2, axis=1)
            elif arr.shape[1] > 2:
                arr = arr[:, :2]
        else:
            raise ValueError(f"expected 1D or 2D audio, got shape {arr.shape}")
        xt = torch.from_numpy(np.ascontiguousarray(arr.T)).to(self.device)
        if sr != SR:
            r = self._resamplers.get(sr)
            if r is None:
                r = AT.Resample(sr, SR).to(self.device)
                self._resamplers[sr] = r
            xt = r(xt)
        if xt.shape[-1] < TARGET_SAMPLES:
            xt = F.pad(xt, (0, TARGET_SAMPLES - xt.shape[-1]))
        elif xt.shape[-1] > TARGET_SAMPLES:
            xt = xt[:, -TARGET_SAMPLES:]
        return xt

    def _spatial_for(self, sed_p: np.ndarray, sad_p: np.ndarray, acc: np.ndarray, idx: int) -> tuple[float, float]:
        w = (sed_p[:, idx] ** 2) * (sad_p + 0.1)
        w_sum = float(w.sum()) + 1e-9
        x = float((acc[:, idx, 0] * w).sum() / w_sum)
        y = float((acc[:, idx, 1] * w).sum() / w_sum)
        d = float((acc[:, idx, 2] * w).sum() / w_sum)
        az = float(np.degrees(np.arctan2(y, max(x, 1e-6))))
        return az, d

    def _decode_one(
        self,
        sed_lg: np.ndarray,
        sad_lg: np.ndarray,
        acc: np.ndarray,
        rms: float = 1.0,
        return_all_spatial: bool = False,
    ) -> list[dict] | tuple[list[dict], dict[str, tuple[float, float]], float]:
        sed_p = 1.0 / (1.0 + np.exp(-np.clip(sed_lg, -30.0, 30.0)))
        sad_p = 1.0 / (1.0 + np.exp(-np.clip(sad_lg[:, 0], -30.0, 30.0)))
        if rms < 5e-4:
            sad_p = sad_p * ((rms / 5e-4) ** 2)
        if self.causal_frames > 0:
            n_tail = min(len(sed_p), self.causal_frames)
            sed_p = sed_p[-n_tail:]
            sad_p = sad_p[-n_tail:]
            acc = acc[-n_tail:]

        max_sad = float(sad_p.max())
        sad_gate = 0.25 * ((max_sad / max(self.sad_threshold, 1e-4)) ** 2) if max_sad < self.sad_threshold else 1.0
        cls_scores_raw = sed_p.max(axis=0) * sad_gate
        scores = {c: float(v) for c, v in zip(self.classes, cls_scores_raw)}

        order = np.argsort(-cls_scores_raw)
        picks = [int(order[0])] + [int(i) for i in order[1:3] if cls_scores_raw[i] >= self.thresholds[i]]

        out = []
        for idx in picks:
            az, d = self._spatial_for(sed_p, sad_p, acc, idx)
            out.append({
                "class": self.classes[idx],
                "scores": scores,
                "azimuth": az,
                "distance": d,
                "sad": max_sad,
            })
        if return_all_spatial:
            sp_map = {self.classes[i]: self._spatial_for(sed_p, sad_p, acc, i) for i in range(len(self.classes))}
            return out, sp_map, max_sad
        return out

    @torch.no_grad()
    def _forward_batch(self, audios, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        batch = torch.stack([self._to_stereo_32k(a, sr) for a in audios], dim=0)
        rms_vec = batch.pow(2).mean(dim=(1, 2)).sqrt().cpu().numpy()
        k = batch.shape[0]
        if k in self._graphs:
            g, s_in, s_sed, s_sad, s_acc = self._graphs[k]
            s_in.copy_(batch)
            g.replay()
            return s_sed.cpu().numpy(), s_sad.cpu().numpy(), s_acc.cpu().numpy(), rms_vec
        if self.device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                sed, sad, acc = self.model(batch)
        else:
            sed, sad, acc = self.model(batch)
        return sed.float().cpu().numpy(), sad.float().cpu().numpy(), acc.float().cpu().numpy(), rms_vec

    @torch.no_grad()
    def predict_detailed_batch(
        self, audios, sr: int
    ) -> tuple[list[list[dict]], list[dict[str, tuple[float, float]]], list[float]]:
        if not audios:
            return [], [], []
        sed_np, sad_np, acc_np, rms_vec = self._forward_batch(audios, sr)
        outs, sp_maps, sad_maxs = [], [], []
        for i in range(len(audios)):
            out_i, sp_i, ms_i = self._decode_one(
                sed_np[i], sad_np[i], acc_np[i], float(rms_vec[i]), return_all_spatial=True
            )
            outs.append(out_i)
            sp_maps.append(sp_i)
            sad_maxs.append(ms_i)
        return outs, sp_maps, sad_maxs

    @torch.no_grad()
    def predict_batch(self, audios, sr: int) -> list[list[dict]]:
        if not audios:
            return []
        sed_np, sad_np, acc_np, rms_vec = self._forward_batch(audios, sr)
        return [self._decode_one(sed_np[i], sad_np[i], acc_np[i], float(rms_vec[i])) for i in range(len(audios))]

    @torch.no_grad()
    def predict(self, audio, sr: int) -> list[dict]:
        return self.predict_batch([audio], sr)[0]
