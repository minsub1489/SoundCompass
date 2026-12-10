"""Lightweight stereo-aware 3-stem neural sound separator (SuDoRM-RF 3-Stem, 32 kHz).

Designed for real-time GPU inference (<= 4-6 ms/hop via FP16 + CUDAGraph) with CPU fallback.
Outputs K=3 stems satisfying strict mixture consistency: sum_k s_k == 0.5 * (L + R).
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as AT

SR = 32000
TARGET_SAMPLES = SR  # 1.0 s nominal window
BUNDLED_CKPT = Path(__file__).parent / "weights" / "neural_sep_3stem.pt"
FALLBACK_CKPT = Path(__file__).resolve().parents[4] / "HaloOverlay" / "training" / "weights" / "neural_sep_3stem.pt"


class _DWConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 5, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(
            channels, channels, kernel_size=kernel_size, stride=stride,
            padding=kernel_size // 2, groups=channels, bias=False,
        )
        self.norm = nn.GroupNorm(1, channels, eps=1e-5)
        self.act = nn.PReLU(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class _UConvBlock(nn.Module):
    """Multi-scale U-Net convolutional block from SuDoRM-RF."""

    def __init__(self, in_ch: int = 128, mid_ch: int = 256, depth: int = 4):
        super().__init__()
        self.depth = depth
        self.in_proj = nn.Sequential(
            nn.Conv1d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(1, mid_ch, eps=1e-5),
            nn.PReLU(mid_ch),
        )
        self.down = nn.ModuleList([_DWConvBlock(mid_ch, kernel_size=5, stride=2) for _ in range(depth)])
        self.bottleneck = nn.Sequential(
            _DWConvBlock(mid_ch, kernel_size=5, stride=1),
            nn.Conv1d(mid_ch, mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(1, mid_ch, eps=1e-5),
            nn.PReLU(mid_ch),
        )
        self.up = nn.ModuleList([_DWConvBlock(mid_ch, kernel_size=5, stride=1) for _ in range(depth)])
        self.fuse = nn.Sequential(
            nn.Conv1d(mid_ch, mid_ch, kernel_size=1, bias=False),
            nn.GroupNorm(1, mid_ch, eps=1e-5),
            nn.PReLU(mid_ch),
        )
        self.out_proj = nn.Conv1d(mid_ch, in_ch, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.in_proj(x)
        skips = [h0]
        h = h0
        for d in self.down:
            h = d(h)
            skips.append(h)
        h = self.bottleneck(h)
        for i, u in enumerate(self.up):
            skip = skips[self.depth - 1 - i]
            h = F.interpolate(h, size=skip.shape[-1], mode="nearest") + skip
            h = u(h)
        h = self.fuse(h + h0)
        return x + self.out_proj(h)


class SuDoRMRF3Stem(nn.Module):
    """Stereo-aware 3-stem time-domain separator at 32 kHz with mixture consistency."""

    def __init__(
        self,
        enc_dim: int = 256,
        bottleneck_dim: int = 128,
        mid_dim: int = 256,
        n_blocks: int = 8,
        upsampling_depth: int = 4,
        n_stems: int = 3,
    ):
        super().__init__()
        self.enc_dim = enc_dim
        self.n_stems = n_stems
        self.stride = 32
        self.pad_mult = self.stride * (2 ** upsampling_depth)  # 512 samples

        self.encoder = nn.Conv1d(2, enc_dim, kernel_size=64, stride=self.stride, padding=16, bias=False)
        self.enc_norm = nn.GroupNorm(1, enc_dim, eps=1e-5)
        self.bottleneck = nn.Conv1d(enc_dim, bottleneck_dim, kernel_size=1, bias=False)
        self.blocks = nn.Sequential(*[
            _UConvBlock(bottleneck_dim, mid_dim, depth=upsampling_depth) for _ in range(n_blocks)
        ])
        self.mask_head = nn.Sequential(
            nn.PReLU(bottleneck_dim),
            nn.Conv1d(bottleneck_dim, n_stems * enc_dim, kernel_size=1, bias=True),
        )
        self.decoder = nn.ConvTranspose1d(enc_dim, 1, kernel_size=64, stride=self.stride, padding=16, bias=False)

    def forward(self, stereo: torch.Tensor) -> torch.Tensor:
        """stereo: (B, 2, L) -> stems: (B, 3, L) with exact sum_k s_k == 0.5 * (L + R)."""
        bsz, _, orig_len = stereo.shape
        x_mono = 0.5 * (stereo[:, 0] + stereo[:, 1])  # (B, L)

        rem = orig_len % self.pad_mult
        pad_len = (self.pad_mult - rem) if rem else 0
        x_in = F.pad(stereo, (0, pad_len)) if pad_len else stereo

        # Per-sample scale normalization makes separation volume-invariant
        scale = torch.sqrt(x_in.var(dim=(1, 2), keepdim=True, unbiased=False) + 1e-10).clamp(min=1e-5)
        x_norm = x_in / scale

        enc = F.relu(self.encoder(x_norm))  # (B, enc_dim, T_enc)
        sep = self.bottleneck(self.enc_norm(enc))
        sep = self.blocks(sep)
        masks = torch.sigmoid(self.mask_head(sep)).view(bsz, self.n_stems, self.enc_dim, -1)

        masked = (enc.unsqueeze(1) * masks).reshape(bsz * self.n_stems, self.enc_dim, -1)
        decoded = self.decoder(masked).view(bsz, self.n_stems, -1)[:, :, :orig_len]
        stems = decoded * scale

        # Mixture consistency projection preserves mixture energy
        residual = (x_mono - stems.sum(dim=1)) / float(self.n_stems)
        return stems + residual.unsqueeze(1)


def _resolve_ckpt(ckpt_path: Path | None) -> Path:
    if ckpt_path is not None:
        p = Path(ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(f"Neural separator checkpoint not found: {p}")
        return p
    for cand in (BUNDLED_CKPT, FALLBACK_CKPT):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Missing neural_sep_3stem.pt; checked {BUNDLED_CKPT} and {FALLBACK_CKPT}")


class NeuralSeparator:
    """Real-time inference wrapper around SuDoRMRF3Stem with FP16 CUDAGraph & active-stem filtering."""

    def __init__(
        self,
        device: str = "cuda",
        ckpt_path: Path | None = None,
        use_cuda_graph: bool = True,
        min_rel_db: float = -22.0,
    ):
        self.device = torch.device(device)
        self.min_rel_db = float(min_rel_db)
        resolved = _resolve_ckpt(ckpt_path)
        ck = torch.load(resolved, map_location="cpu", weights_only=True)
        cfg = ck.get("config", {})
        self.model = SuDoRMRF3Stem(**cfg)
        self.model.load_state_dict(ck["state"])
        self.model.to(self.device).eval().requires_grad_(False)

        self._res_in: dict[int, AT.Resample] = {}
        self._res_out: dict[int, AT.Resample] = {}
        self._graph: tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor] | None = None
        if self.device.type == "cuda" and use_cuda_graph:
            self._init_cuda_graph()

    def _init_cuda_graph(self) -> None:
        try:
            self.model.half()
            s_in = torch.zeros((1, 2, TARGET_SAMPLES), dtype=torch.float16, device=self.device)
            s_out = torch.zeros((1, 3, TARGET_SAMPLES), dtype=torch.float32, device=self.device)
            with torch.no_grad():
                for _ in range(3):
                    s_out.copy_(self.model(s_in).float())
                torch.cuda.synchronize(self.device)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    s_out.copy_(self.model(s_in).float())
            self._graph = (g, s_in, s_out)
        except Exception:
            self._graph = None
            self.model.float()

    @torch.no_grad()
    def separate_raw(self, audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (stems (3, N_out), mix_mono (N_out,)) at input sample rate sr."""
        arr = np.asarray(audio, dtype=np.float32)
        orig_len = arr.shape[0]
        if arr.ndim == 1:
            stereo_in = np.stack([arr, arr], axis=1)
        elif arr.ndim == 2:
            if arr.shape[1] == 1:
                stereo_in = np.repeat(arr, 2, axis=1)
            else:
                stereo_in = arr[:, :2]
        else:
            raise ValueError(f"expected 1D or 2D audio, got shape {arr.shape}")

        xt = torch.from_numpy(np.ascontiguousarray(stereo_in.T)).to(self.device)  # (2, N)
        if sr != SR:
            r_in = self._res_in.get(sr)
            if r_in is None:
                r_in = AT.Resample(sr, SR).to(self.device)
                self._res_in[sr] = r_in
            xt32 = r_in(xt)
        else:
            xt32 = xt

        len32 = xt32.shape[-1]
        if self._graph is not None and len32 <= TARGET_SAMPLES:
            g, s_in, s_out = self._graph
            padded = F.pad(xt32, (0, TARGET_SAMPLES - len32)) if len32 < TARGET_SAMPLES else xt32
            s_in.copy_(padded.unsqueeze(0).half())
            g.replay()
            stems32 = s_out[0, :, :len32].clone()
        else:
            inp = xt32.unsqueeze(0).half() if self._graph is not None else xt32.unsqueeze(0)
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    stems32 = self.model(inp)[0].float()
            else:
                stems32 = self.model(inp)[0].float()

        if sr != SR:
            r_out = self._res_out.get(sr)
            if r_out is None:
                r_out = AT.Resample(SR, sr).to(self.device)
                self._res_out[sr] = r_out
            stems_sr = r_out(stems32)
        else:
            stems_sr = stems32

        if stems_sr.shape[-1] < orig_len:
            stems_sr = F.pad(stems_sr, (0, orig_len - stems_sr.shape[-1]))
        else:
            stems_sr = stems_sr[:, :orig_len]

        mono_mix = 0.5 * (stereo_in[:, 0] + stereo_in[:, 1])
        return stems_sr.cpu().numpy(), mono_mix

    @torch.no_grad()
    def separate(self, audio: np.ndarray, sr: int, min_rel_db: float | None = None) -> list[np.ndarray]:
        """Separate audio into up to 3 active (N, 1) float32 stems above min_rel_db relative to peak/mix."""
        thresh_db = self.min_rel_db if min_rel_db is None else float(min_rel_db)
        stems, mono_mix = self.separate_raw(audio, sr)
        mix_rms = float(np.sqrt(np.mean(mono_mix ** 2)) + 1e-12)
        rms_list = [float(np.sqrt(np.mean(stems[k] ** 2)) + 1e-12) for k in range(stems.shape[0])]
        ref_rms = max(mix_rms, max(rms_list))
        order = sorted(range(len(rms_list)), key=lambda k: -rms_list[k])
        active = [
            stems[k, :, None].astype(np.float32, copy=False)
            for k in order
            if 20.0 * np.log10(rms_list[k] / ref_rms) >= thresh_db
        ]
        if not active:
            return [mono_mix[:, None].astype(np.float32, copy=False)]
        return active
