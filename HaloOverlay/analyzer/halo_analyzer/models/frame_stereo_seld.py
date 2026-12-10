"""2026 Frame-Level Dual-Branch Stereo SED-SELD (frame_stereo_seld).

Operates on 1.0 s stereo audio at 32 kHz (T=20 frames, 50 ms/frame, zero 10 s zero-padding):
  - Branch 1: EfficientAT mn10_as frame features (frozen BatchNorm2d) + Attentive Freq Pooling
  - Branch 2: 6-ch stereo spatial-acoustic STFT features (Mid, Side, MS-IV Real, MS-IV Imag, ILD, MSC)
              encoded by a 4-stage ResNet + Frequency-Dynamic Conv (FDY-Conv)
  - Temporal Neck: Residual BiGRU + Multi-Head Self-Attention over T=20 (50 ms) frames
  - Multi-Task Heads: Frame SED (16), Zero-Target SAD (1), Class-Conditioned Spatial ACCDOA (16, 3)

Serves simultaneously as --classifier frame_stereo_seld and --spatial frame_stereo_seld in a single pass.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF
import torchaudio.transforms as AT

from .efficientat.model import get_model
from .efficientat.preprocess import AugmentMelSTFT

SR = 32000
TARGET_SAMPLES = SR
N_FRAMES = 20  # 50 ms/frame over 1.0 s

BUNDLED_CKPT = Path(__file__).parent / "weights" / "frame_stereo_seld.pt"
FALLBACK_CKPT = Path(__file__).resolve().parents[4] / "HaloOverlay" / "training" / "weights" / "frame_stereo_seld.pt"


class StereoSpatialExtractor(nn.Module):
    """Extract 6-channel stereo spatial-acoustic mel features (B, 6, 64, 100) from 32 kHz stereo (B, 2, 32000).

    Channels: [Mid log-mel, Side log-mel, MS-IV Real, MS-IV Imag, ILD, Magnitude-Squared Coherence].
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

    def forward(self, stereo: torch.Tensor) -> torch.Tensor:
        """stereo: (B, 2, L) float32 -> (B, 6, 64, 100) float32."""
        b, _, n = stereo.shape
        x = stereo.reshape(b * 2, n).float()
        spec = torch.stft(
            x, n_fft=self.n_fft, hop_length=self.hop_length, win_length=self.n_fft,
            window=self.window, center=True, pad_mode="reflect", return_complex=True,
        )
        # Keep exactly 100 frames (10 ms/frame over 1.0 s)
        t_keep = min(100, spec.shape[-1])
        spec = spec[:, :, :t_keep]
        if t_keep < 100:
            spec = F.pad(spec, (0, 100 - t_keep))
        spec = spec.view(b, 2, spec.shape[1], 100)

        z_l, z_r = spec[:, 0], spec[:, 1]
        m = 0.5 * (z_l + z_r)
        s = 0.5 * (z_l - z_r)

        p_l = z_l.real ** 2 + z_l.imag ** 2
        p_r = z_r.real ** 2 + z_r.imag ** 2
        p_m = m.real ** 2 + m.imag ** 2
        p_s = s.real ** 2 + s.imag ** 2
        cross_re = m.real * s.real + m.imag * s.imag
        cross_im = m.imag * s.real - m.real * s.imag

        melW = self.melW
        mel_pm = torch.matmul(melW, p_m)
        mel_ps = torch.matmul(melW, p_s)
        mel_pl = torch.matmul(melW, p_l)
        mel_pr = torch.matmul(melW, p_r)
        mel_cre = torch.matmul(melW, cross_re)
        mel_cim = torch.matmul(melW, cross_im)
        denom_ms = mel_pm + mel_ps + 1e-6

        ch_mid = (torch.log10(mel_pm + 1e-6) + 3.0) * 0.25
        ch_side = (torch.log10(mel_ps + 1e-6) + 3.0) * 0.25
        ch_iv_re = mel_cre / denom_ms
        ch_iv_im = mel_cim / denom_ms
        ch_ild = 0.5 * (torch.log(mel_pr + 1e-6) - torch.log(mel_pl + 1e-6))

        # Temporally smoothed cross-spectrum (3-frame avg) for genuine direct-to-reverb MSC in [0, 1]
        sm_cre = F.avg_pool1d(mel_cre.reshape(b * 64, 1, 100), 3, stride=1, padding=1).view(b, 64, 100)
        sm_cim = F.avg_pool1d(mel_cim.reshape(b * 64, 1, 100), 3, stride=1, padding=1).view(b, 64, 100)
        sm_pm = F.avg_pool1d(mel_pm.reshape(b * 64, 1, 100), 3, stride=1, padding=1).view(b, 64, 100)
        sm_ps = F.avg_pool1d(mel_ps.reshape(b * 64, 1, 100), 3, stride=1, padding=1).view(b, 64, 100)
        ch_msc = ((sm_cre ** 2 + sm_cim ** 2) / (sm_pm * sm_ps + 1e-6)).clamp(0.0, 1.0)

        return torch.stack([ch_mid, ch_side, ch_iv_re, ch_iv_im, ch_ild, ch_msc], dim=1)


class FDYConv2d(nn.Module):
    """Frequency-Dynamic 2D Convolution (K=4 frequency-adaptive basis kernels)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: tuple[int, int] = (1, 1),
                 padding: int = 1, n_basis: int = 4):
        super().__init__()
        self.n_basis = n_basis
        self.stride = stride
        self.padding = padding
        self.weight = nn.Parameter(torch.empty(n_basis, out_ch, in_ch, kernel_size, kernel_size))
        nn.init.kaiming_normal_(self.weight.view(n_basis * out_ch, in_ch, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.zeros(n_basis, out_ch))
        self.attn = nn.Sequential(
            nn.Conv1d(in_ch, max(16, in_ch // 2), kernel_size=1),
            nn.GELU(),
            nn.Conv1d(max(16, in_ch // 2), n_basis, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pool along time -> frequency profile (B, C, F) -> basis weights (B, K, F) -> avg over F (B, K)
        freq_prof = x.mean(dim=-1)
        w = torch.softmax(self.attn(freq_prof).mean(dim=-1), dim=1)  # (B, K)
        outs = []
        for k in range(self.n_basis):
            y_k = F.conv2d(x, self.weight[k], self.bias[k], stride=self.stride, padding=self.padding)
            outs.append(y_k * w[:, k].view(-1, 1, 1, 1))
        return sum(outs)


class _SpatialResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: tuple[int, int] = (1, 1), use_fdy: bool = False):
        super().__init__()
        self.conv1 = (
            FDYConv2d(in_ch, out_ch, 3, stride=stride, padding=1)
            if use_fdy else nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        )
        self.gn1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.skip = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.GroupNorm(min(8, out_ch), out_ch))
            if (in_ch != out_ch or stride != (1, 1))
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class FrameStereoSELD(nn.Module):
    """Dual-branch 2026 Frame-Level Stereo SED-SELD predicting SED, SAD, and class-conditioned ACCDOA."""

    def __init__(self, classes: list[str], use_pretrained_eat: bool = True):
        super().__init__()
        self.classes = list(classes)
        n_cls = len(self.classes)

        # Branch 1: EfficientAT mn10 semantic + mid-level frame features
        self.eat_mel = AugmentMelSTFT(n_mels=128, sr=SR, win_length=800, hopsize=320)
        pretrained_name = "mn10_as" if use_pretrained_eat else None
        self.eat = get_model(width_mult=1.0, pretrained_name=pretrained_name)
        self.b1_attn_pool = nn.Conv2d(960, 1, kernel_size=1)
        self.b1_mid_pool = nn.Conv2d(80, 1, kernel_size=1)
        self.b1_proj = nn.Sequential(
            nn.Conv1d(960 + 80, 384, kernel_size=3, padding=1),
            nn.GroupNorm(8, 384),
            nn.GELU(),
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

        # Temporal Fusion Neck (50 ms resolution, T=20 frames)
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

        # Multi-task frame heads (plus EfficientAT global semantic residual head)
        self.sem_head = nn.Sequential(
            nn.LayerNorm(960),
            nn.Dropout(0.2),
            nn.Linear(960, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, n_cls),
        )
        self.sed_head = nn.Sequential(nn.Linear(384, 256), nn.GELU(), nn.Dropout(0.15), nn.Linear(256, n_cls))
        self.sad_head = nn.Sequential(nn.Linear(384, 64), nn.GELU(), nn.Linear(64, 1))
        self.accdoa_head = nn.Sequential(nn.Linear(384, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, n_cls * 3))

    def freeze_eat_bn(self) -> None:
        for m in self.eat.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
                m.requires_grad_(False)

    def _forward_branch1(self, mono: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            mel = self.eat_mel(mono).unsqueeze(1)
        h = mel
        h10 = None
        for idx, block in enumerate(self.eat.features):
            h = block(h)
            if idx == 10:
                h10 = h
        # Attentive frequency pooling preserving temporal dimension -> interpolate to T=20
        w16 = torch.softmax(self.b1_attn_pool(h), dim=2)
        f16 = (h * w16).sum(dim=2)  # (B, 960, T16)
        f16_up = F.interpolate(f16, size=N_FRAMES, mode="linear", align_corners=False)

        w10 = torch.softmax(self.b1_mid_pool(h10), dim=2)
        f10 = (h10 * w10).sum(dim=2)  # (B, 80, T10)
        f10_up = F.interpolate(f10, size=N_FRAMES, mode="linear", align_corners=False)

        b1 = self.b1_proj(torch.cat([f16_up, f10_up], dim=1))  # (B, 384, 20)
        return b1.transpose(1, 2), h.mean(dim=(2, 3))  # (B, 20, 384), (B, 960)

    def _forward_branch2(self, stereo: torch.Tensor) -> torch.Tensor:
        feat = self.spatial_ext(stereo)  # (B, 6, 64, 100)
        h = self.b2_stem(feat)
        h = self.b2_s2(h)
        h = self.b2_s3(h)
        h = self.b2_s4(h)  # (B, 256, 2, 25)
        h = h.mean(dim=2)  # (B, 256, 25)
        h_up = F.interpolate(h, size=N_FRAMES, mode="linear", align_corners=False)
        return h_up.transpose(1, 2)  # (B, 20, 256)

    def forward(self, stereo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """stereo: (B, 2, 32000) -> sed_logits (B, 20, C), sad_logits (B, 20, 1), accdoa (B, 20, C, 3)."""
        mono = 0.5 * (stereo[:, 0] + stereo[:, 1])
        b1, h_pool = self._forward_branch1(mono)
        b2 = self._forward_branch2(stereo)

        x = self.fuse_proj(torch.cat([b1, b2], dim=-1))
        g, _ = self.bigru(x)
        x = self.gru_norm(x + g)
        att, _ = self.mhsa(x, x, x)
        x = self.mhsa_norm(x + att)

        sad_logits = self.sad_head(x)
        sed_logits = 1.5 * torch.tanh(self.sed_head(x)) + self.sem_head(h_pool).unsqueeze(1)
        raw_sp = self.accdoa_head(x).view(stereo.shape[0], N_FRAMES, len(self.classes), 3)
        az_x = torch.sigmoid(raw_sp[..., 0])          # cos(az_fold) >= 0
        az_y = torch.tanh(raw_sp[..., 1])             # sin(az_fold) in [-1, 1]
        dist_m = torch.exp(raw_sp[..., 2].clamp(-0.5, 3.8)).clamp(1.0, 40.0)
        accdoa = torch.stack([az_x, az_y, dist_m], dim=-1)
        return sed_logits, sad_logits, accdoa


def _resolve_ckpt(ckpt_path: Path | None) -> Path:
    if ckpt_path is not None:
        p = Path(ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(f"FrameStereoSELD checkpoint not found: {p}")
        return p
    for cand in (BUNDLED_CKPT, FALLBACK_CKPT):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Missing frame_stereo_seld.pt; checked {BUNDLED_CKPT} and {FALLBACK_CKPT}")


class Adapter:
    """Unified Frame-Level Stereo SED-SELD adapter (--classifier & --spatial)."""

    name = "frame_stereo_seld (2026 50ms dual-branch SED-SELD)"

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
        self.model = FrameStereoSELD(self.classes, use_pretrained_eat=False)
        self.model.load_state_dict(ck["state"])
        self.model.to(self.device).eval().requires_grad_(False)
        self.model.freeze_eat_bn()

        th_map = ck.get("class_thresholds", {})
        self.recommended_thresholds = {c: float(th_map.get(c, 0.4)) for c in self.classes}
        self.thresholds = np.array([self.recommended_thresholds[c] for c in self.classes], dtype=np.float32)
        self.sad_threshold = float(sad_threshold if sad_threshold is not None else ck.get("sad_threshold", 0.35))
        self.hybrid_weight = float(ck.get("hybrid_weight", 0.65))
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
            for k in (1, 2, 3, 4):
                s_in = torch.zeros((k, 2, TARGET_SAMPLES), dtype=torch.float32, device=self.device)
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

    def _to_stereo_32k(self, audio, sr: int) -> torch.Tensor:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.stack([arr, arr], axis=1)
        elif arr.ndim == 2:
            if arr.shape[1] == 1:
                arr = np.repeat(arr, 2, axis=1)
            elif arr.shape[1] > 2:
                arr = arr[:, :2]
        else:
            raise ValueError(f"expected 1D or 2D audio, got shape {arr.shape}")
        xt = torch.from_numpy(np.ascontiguousarray(arr.T)).to(self.device)  # (2, N)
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
        """Decode (20, C), (20, 1), (20, C, 3) -> single SAD gate only (no double sed*sad attenuation)."""
        sed_p = 1.0 / (1.0 + np.exp(-np.clip(sed_lg, -30.0, 30.0)))
        sad_p = 1.0 / (1.0 + np.exp(-np.clip(sad_lg[:, 0], -30.0, 30.0)))
        # Suppress digital silence / sub-noise-floor inputs (<-66 dBFS) cleanly
        if rms < 5e-4:
            sad_p = sad_p * ((rms / 5e-4) ** 2)
        if self.causal_frames > 0:
            n_tail = min(len(sed_p), self.causal_frames)
            sed_p = sed_p[-n_tail:]
            sad_p = sad_p[-n_tail:]
            acc = acc[-n_tail:]

        # Single clean SAD gate: unattenuated sed_p.max(0) when max_sad >= sad_threshold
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
    def predict_probs_batch(self, audios, sr: int) -> np.ndarray:
        res = self.predict_batch(audios, sr)
        out = np.zeros((len(res), len(self.classes)), dtype=np.float32)
        for i, items in enumerate(res):
            sc = items[0]["scores"]
            for j, c in enumerate(self.classes):
                out[i, j] = float(sc[c])
        return out

    def _forward_np(self, audios, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        batch = torch.stack([self._to_stereo_32k(a, sr) for a in audios], dim=0)  # (B, 2, 32000)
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
    ) -> tuple[list[list[dict]], list[dict[str, tuple[float, float]]], np.ndarray]:
        """Return (decoded_events, per_class_spatial_maps, sad_max_vec) in one forward pass."""
        if not audios:
            return [], [], np.zeros((0,), dtype=np.float32)
        sed_np, sad_np, acc_np, rms_vec = self._forward_np(audios, sr)
        outs, sp_maps, sad_maxs = [], [], []
        for i in range(len(audios)):
            out, sp_m, sm = self._decode_one(
                sed_np[i], sad_np[i], acc_np[i], float(rms_vec[i]), return_all_spatial=True
            )
            outs.append(out)
            sp_maps.append(sp_m)
            sad_maxs.append(sm)
        return outs, sp_maps, np.asarray(sad_maxs, dtype=np.float32)

    @torch.no_grad()
    def predict_batch(self, audios, sr: int) -> list[list[dict]]:
        if not audios:
            return []
        sed_np, sad_np, acc_np, rms_vec = self._forward_np(audios, sr)
        return [self._decode_one(sed_np[i], sad_np[i], acc_np[i], float(rms_vec[i])) for i in range(len(audios))]

    @torch.no_grad()
    def predict(self, audio, sr: int) -> list[dict]:
        return self.predict_batch([audio], sr)[0]
