"""2026 Native 7.1/5.1 Surround Frame-Level SELD (`frame_surround71_seld`).

Supports 8-channel (7.1) and 6-channel (5.1) audio natively at 32 kHz (T=20 frames, 50 ms/frame):
  - Branch 1: Clean AudioSet EfficientAT `mn40_as_ext` frame features (Frozen-BN .eval())
  - Branch 2: 10-channel 360-deg spatial-acoustic extractor (7 speaker log-mels + normalized
              360-deg energy vector (E_x, E_y) + directional concentration) + FDY-ResNet
  - Temporal Neck: Residual BiGRU + MHSA -> T=20 (50 ms) frame SED, Zero-Target SAD, and
                   full 360-deg class-conditioned ACCDOA (cos_az, sin_az, dist_m)

Exposes `supports_surround = True` and `fb_certainty = 1.0` so `Analyzer.process()` bypasses
heuristic `surround_peaks + steer` and emits exact 360-deg per-class (azimuth, dist_m) in 1 pass.
"""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF
import torchaudio.transforms as AT

from .efficientat.model import get_model
from .efficientat.preprocess import AugmentMelSTFT
from .frame_stereo_seld import FDYConv2d, _SpatialResBlock

SR = 32000
TARGET_SAMPLES = SR
N_FRAMES = 20

# Directional 7.1 channels in Windows order (excluding LFE ch 3): FL, FR, C, BL, BR, SL, SR
DIR_CHS_71 = [0, 1, 2, 4, 5, 6, 7]
DIR_ANGLES_DEG = [-30.0, 30.0, 0.0, -150.0, 150.0, -90.0, 90.0]

BUNDLED_CKPT = Path(__file__).parent / "weights" / "frame_surround71_seld.pt"
FALLBACK_CKPT = Path(__file__).resolve().parents[4] / "HaloOverlay" / "training" / "weights" / "frame_surround71_seld.pt"


class Surround71SpatialExtractor(nn.Module):
    """Extract 10-channel 360-deg spatial-acoustic mel features (B, 10, 64, 100) from 8ch 32 kHz audio.

    Channels:
      0..6: 7 directional speaker log-mels (FL, FR, C, BL, BR, SL, SR)
      7..8: Normalized 360-deg energy vector (E_x = sum p_s cos(a_s), E_y = sum p_s sin(a_s))
      9:    Directional concentration sqrt(E_x^2 + E_y^2) in [0, 1]
    """

    def __init__(self, sr: int = SR, n_fft: int = 1024, hop_length: int = 320, n_mels: int = 64):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft, periodic=True))
        melW = AF.melscale_fbanks(
            n_freqs=n_fft // 2 + 1,
            f_min=50.0,
            f_max=14000.0,
            n_mels=n_mels,
            sample_rate=sr,
            norm="slaney",
            mel_scale="slaney",
        ).T.contiguous()
        self.register_buffer("melW", melW.float())
        ang = torch.tensor([math.radians(a) for a in DIR_ANGLES_DEG], dtype=torch.float32)
        self.register_buffer("cos_vec", torch.cos(ang).view(1, 7, 1, 1))
        self.register_buffer("sin_vec", torch.sin(ang).view(1, 7, 1, 1))

    def forward(self, audio_8ch: torch.Tensor) -> torch.Tensor:
        """audio_8ch: (B, 8, L) float32 -> (B, 10, 64, 100) float32."""
        b, _, n = audio_8ch.shape
        dir_sig = audio_8ch[:, DIR_CHS_71, :]  # (B, 7, L)
        x = dir_sig.reshape(b * 7, n).float()
        spec = torch.stft(
            x, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.n_fft,
            window=self.window, center=True, pad_mode="reflect", return_complex=True,
        )
        t_keep = min(100, spec.shape[-1])
        spec = spec[:, :, :t_keep]
        if t_keep < 100:
            spec = F.pad(spec, (0, 100 - t_keep))
        power = (spec.real ** 2 + spec.imag ** 2).view(b * 7, spec.shape[1], 100)
        mel_p = torch.matmul(self.melW, power).view(b, 7, 64, 100)

        ch_mels = (torch.log10(mel_p + 1e-6) + 3.0) * 0.25  # (B, 7, 64, 100)
        tot_p = mel_p.sum(dim=1) + 1e-6  # (B, 64, 100)
        ex = (mel_p * self.cos_vec).sum(dim=1) / tot_p
        ey = (mel_p * self.sin_vec).sum(dim=1) / tot_p
        conc = torch.sqrt((ex ** 2 + ey ** 2).clamp(min=0.0)).clamp(0.0, 1.0)
        return torch.cat([ch_mels, ex.unsqueeze(1), ey.unsqueeze(1), conc.unsqueeze(1)], dim=1)


class FrameSurround71SELD(nn.Module):
    """Native 7.1/5.1 dual-branch 50 ms frame SELD predicting SED, SAD, and 360-deg ACCDOA."""

    def __init__(self, classes: list[str], use_pretrained_mn40: bool = True):
        super().__init__()
        self.classes = list(classes)
        n_cls = len(self.classes)

        # Branch 1: Clean AudioSet EfficientAT mn40_as_ext (never collect_train)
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

        # Branch 2: 10-ch 360-deg spatial-acoustic ResNet + FDY-Conv
        self.spatial_ext = Surround71SpatialExtractor(sr=SR)
        self.b2_stem = nn.Sequential(
            nn.Conv2d(10, 48, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
        )
        self.b2_s2 = _SpatialResBlock(48, 96, stride=(2, 2), use_fdy=True)
        self.b2_s3 = _SpatialResBlock(96, 160, stride=(2, 1), use_fdy=True)
        self.b2_s4 = _SpatialResBlock(160, 256, stride=(4, 2), use_fdy=False)

        # Temporal Fusion Neck (T=20 frames, 50 ms resolution)
        self.fuse_proj = nn.Sequential(
            nn.Linear(384 + 256, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.bigru = nn.GRU(384, 192, num_layers=2, batch_first=True, dropout=0.15, bidirectional=True)
        self.gru_norm = nn.LayerNorm(384)
        self.mhsa = nn.MultiheadAttention(384, num_heads=6, dropout=0.1, batch_first=True)
        self.mhsa_norm = nn.LayerNorm(384)

        self.sed_head = nn.Sequential(nn.Linear(384, 256), nn.GELU(), nn.Dropout(0.15), nn.Linear(256, n_cls))
        self.sad_head = nn.Sequential(nn.Linear(384, 64), nn.GELU(), nn.Linear(64, 1))
        self.accdoa_head = nn.Sequential(nn.Linear(384, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, n_cls * 3))

    def freeze_mn_bn(self) -> None:
        for m in self.mn.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
                m.requires_grad_(False)

    def _forward_branch1(self, omni_mono: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            mel = self.mn_mel(omni_mono.float()).unsqueeze(1)
        h = mel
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

    def _forward_branch2(self, audio_8ch: torch.Tensor) -> torch.Tensor:
        feat = self.spatial_ext(audio_8ch)  # FP32 STFT features -> (B, 10, 64, 100)
        h = self.b2_stem(feat.to(next(self.b2_stem.parameters()).dtype))
        h = self.b2_s2(h)
        h = self.b2_s3(h)
        h = self.b2_s4(h).mean(dim=2)
        h_up = F.interpolate(h, size=N_FRAMES, mode="linear", align_corners=False)
        return h_up.transpose(1, 2)

    def forward(self, audio_8ch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """audio_8ch: (B, 8, 32000) -> sed_logits (B,20,C), sad_logits (B,20,1), accdoa_360 (B,20,C,3)."""
        omni = audio_8ch[:, DIR_CHS_71, :].mean(dim=1)
        b1, h_pool = self._forward_branch1(omni)
        b2 = self._forward_branch2(audio_8ch)

        x = self.fuse_proj(torch.cat([b1, b2], dim=-1))
        g, _ = self.bigru(x)
        x = self.gru_norm(x + g)
        att, _ = self.mhsa(x, x, x)
        x = self.mhsa_norm(x + att)

        sad_logits = self.sad_head(x)
        sed_logits = 1.5 * torch.tanh(self.sed_head(x)) + self.sem_head(h_pool).unsqueeze(1)
        raw_sp = self.accdoa_head(x).view(audio_8ch.shape[0], N_FRAMES, len(self.classes), 3)
        # Full 360-deg azimuth vector: both cos(az) and sin(az) via tanh in [-1, 1]
        az_x = torch.tanh(raw_sp[..., 0])
        az_y = torch.tanh(raw_sp[..., 1])
        dist_m = torch.exp(raw_sp[..., 2].clamp(-0.5, 3.8)).clamp(1.0, 40.0)
        accdoa = torch.stack([az_x, az_y, dist_m], dim=-1)
        return sed_logits, sad_logits, accdoa


def _map_to_8ch(arr: np.ndarray) -> np.ndarray:
    """Convert (N, C) audio (8ch 7.1, 6ch 5.1, or 2ch/1ch fallback) into (8, N) 7.1 tensor input."""
    if arr.ndim == 1:
        arr = arr[:, None]
    n, ch = arr.shape
    if ch == 8:
        return np.ascontiguousarray(arr.T)
    out = np.zeros((8, n), dtype=np.float32)
    if ch == 6:
        # 5.1 -> 7.1: FL, FR, C, LFE match 0..3; ch4 (-110°) & ch5 (+110°) split energy between SL/BL and SR/BR
        out[0] = arr[:, 0]
        out[1] = arr[:, 1]
        out[2] = arr[:, 2]
        out[3] = arr[:, 3]
        c_side = math.cos(math.pi / 6.0)
        c_back = math.sin(math.pi / 6.0)
        out[6] = arr[:, 4] * c_side
        out[4] = arr[:, 4] * c_back
        out[7] = arr[:, 5] * c_side
        out[5] = arr[:, 5] * c_back
        return out
    if ch >= 2:
        # Stereo fallback distributed symmetrically across front/side/rear L & R
        s = 1.0 / math.sqrt(3.0)
        out[0] = arr[:, 0] * s
        out[4] = arr[:, 0] * s
        out[6] = arr[:, 0] * s
        out[1] = arr[:, 1] * s
        out[5] = arr[:, 1] * s
        out[7] = arr[:, 1] * s
        return out
    out[2] = arr[:, 0]
    return out


def _resolve_ckpt(ckpt_path: Path | None) -> Path:
    if ckpt_path is not None:
        p = Path(ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(f"FrameSurround71SELD checkpoint not found: {p}")
        return p
    for cand in (BUNDLED_CKPT, FALLBACK_CKPT):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Missing frame_surround71_seld.pt; checked {BUNDLED_CKPT} and {FALLBACK_CKPT}")


class Adapter:
    """Native 7.1/5.1 Surround SELD adapter (`supports_surround=True`, `fb_certainty=1.0`)."""

    name = "frame_surround71_seld (2026 native 8ch/6ch 360-deg SELD)"
    supports_surround = True
    fb_certainty = 1.0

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
        resolved = _resolve_ckpt(ckpt_path)
        ck = torch.load(resolved, map_location="cpu", weights_only=True)
        self.classes = list(ck["classes"])
        self.model = FrameSurround71SELD(self.classes, use_pretrained_mn40=False)
        self.model.load_state_dict(ck["state"])
        self.model.to(self.device).eval().requires_grad_(False)
        self.model.freeze_mn_bn()

        th_map = ck.get("class_thresholds", {})
        self.recommended_thresholds = {c: float(th_map.get(c, 0.4)) for c in self.classes}
        self.thresholds = np.array([self.recommended_thresholds[c] for c in self.classes], dtype=np.float32)
        self.sad_threshold = float(sad_threshold if sad_threshold is not None else ck.get("sad_threshold", 0.25))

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
            for k in (1, 2, 3, 4):
                s_in = torch.zeros((k, 8, TARGET_SAMPLES), dtype=torch.float32, device=self.device)
                s_sed = torch.zeros((k, N_FRAMES, len(self.classes)), dtype=torch.float32, device=self.device)
                s_sad = torch.zeros((k, N_FRAMES, 1), dtype=torch.float32, device=self.device)
                s_acc = torch.zeros((k, N_FRAMES, len(self.classes), 3), dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    for _ in range(3):
                        with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                            a, b, c = self.model(s_in)
                        s_sed.copy_(a.float()); s_sad.copy_(b.float()); s_acc.copy_(c.float())
                    torch.cuda.synchronize(self.device)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                            a, b, c = self.model(s_in)
                        s_sed.copy_(a.float()); s_sad.copy_(b.float()); s_acc.copy_(c.float())
                self._graphs[k] = (g, s_in, s_sed, s_sad, s_acc)
        except Exception:
            self._graphs.clear()

    def _to_8ch_32k(self, audio, sr: int) -> torch.Tensor:
        arr = np.asarray(audio, dtype=np.float32)
        xt = torch.from_numpy(_map_to_8ch(arr)).to(self.device)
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

    def _spatial_for(
        self, sed_p: np.ndarray, sad_p: np.ndarray, acc: np.ndarray, idx: int
    ) -> tuple[float, float]:
        w = (sed_p[:, idx] ** 2) * (sad_p + 0.1)
        w_sum = float(w.sum()) + 1e-9
        x = float((acc[:, idx, 0] * w).sum() / w_sum)
        y = float((acc[:, idx, 1] * w).sum() / w_sum)
        d = float((acc[:, idx, 2] * w).sum() / w_sum)
        az = float(np.degrees(np.arctan2(y, x)))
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
        batch = torch.stack([self._to_8ch_32k(a, sr) for a in audios], dim=0)
        rms_vec = batch[:, DIR_CHS_71, :].pow(2).mean(dim=(1, 2)).sqrt().cpu().numpy()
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
