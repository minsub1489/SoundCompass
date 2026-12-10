"""Neural Spatial Target Sound Extraction (`SpatialTSE`) UNet.

2-4M parameter 2D STFT Complex-Ratio-Masking (CRM) UNet with FiLM `(cos(az), sin(az))` conditioning:
  - Input: stereo 32 kHz (B, 2, 32000) -> 6-ch STFT features [L_re, L_im, R_re, R_im, cos(IPD), sin(IPD)]
  - Output: extracted mono 32 kHz waveform (B, 32000) via dual-channel CRM `M_L * Z_L + M_R * Z_R`
  - Inference: BF16/FP16 CUDA Graph UNet (`k=1..3`, <= 5 ms).
"""
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as AT

SR = 32000
TARGET_SAMPLES = SR
N_FFT = 512
HOP_LENGTH = 160

BUNDLED_CKPT = Path(__file__).parent / "weights" / "spatial_tse.pt"
FALLBACK_CKPT = Path(__file__).resolve().parents[4] / "HaloOverlay" / "training" / "weights" / "spatial_tse.pt"


def resolve_ckpt(ckpt_path: Path | None = None) -> Path:
    if ckpt_path is not None:
        p = Path(ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(f"SpatialTSE checkpoint not found: {p}")
        return p
    for cand in (BUNDLED_CKPT, FALLBACK_CKPT):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Missing spatial_tse.pt; checked {BUNDLED_CKPT} and {FALLBACK_CKPT}")


class _FiLMResBlock(nn.Module):
    def __init__(self, ch: int, cond_dim: int = 128):
        super().__init__()
        groups = next(g for g in (8, 4, 2, 1) if ch % g == 0)
        self.norm1 = nn.GroupNorm(groups, ch)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.film = nn.Linear(cond_dim, ch * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gb = self.film(cond).view(x.shape[0], 2, x.shape[1], 1, 1)
        gamma, beta = gb[:, 0], gb[:, 1]
        h = F.silu(self.norm1(x))
        h = h * (1.0 + gamma) + beta
        h = self.conv1(h)
        h = F.silu(self.norm2(h))
        h = self.conv2(h)
        return x + h


class SpatialTSEUNet(nn.Module):
    """~3.1M param 2D STFT CRM UNet with FiLM azimuth conditioning."""

    def __init__(self, chans: tuple[int, int, int, int] = (32, 64, 128, 192), cond_dim: int = 128):
        super().__init__()
        c1, c2, c3, c4 = chans
        self.cond_mlp = nn.Sequential(
            nn.Linear(2, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        self.stem = nn.Conv2d(6, c1, 3, padding=1, bias=False)
        self.enc1 = _FiLMResBlock(c1, cond_dim)
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False)
        self.enc2 = _FiLMResBlock(c2, cond_dim)
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1, bias=False)
        self.enc3 = _FiLMResBlock(c3, cond_dim)
        self.down3 = nn.Conv2d(c3, c4, 3, stride=2, padding=1, bias=False)

        self.bot1 = _FiLMResBlock(c4, cond_dim)
        self.bot2 = _FiLMResBlock(c4, cond_dim)

        self.up3 = nn.Conv2d(c4, c3, 1, bias=False)
        self.red3 = nn.Conv2d(c3 * 2, c3, 3, padding=1, bias=False)
        self.dec3 = _FiLMResBlock(c3, cond_dim)

        self.up2 = nn.Conv2d(c3, c2, 1, bias=False)
        self.red2 = nn.Conv2d(c2 * 2, c2, 3, padding=1, bias=False)
        self.dec2 = _FiLMResBlock(c2, cond_dim)

        self.up1 = nn.Conv2d(c2, c1, 1, bias=False)
        self.red1 = nn.Conv2d(c1 * 2, c1, 3, padding=1, bias=False)
        self.dec1 = _FiLMResBlock(c1, cond_dim)

        self.out_norm = nn.GroupNorm(next(g for g in (8, 4, 2, 1) if c1 % g == 0), c1)
        self.out_conv = nn.Conv2d(c1, 4, 3, padding=1)

    def forward(self, feat: torch.Tensor, az_vec: torch.Tensor) -> torch.Tensor:
        """feat: (B, 6, Fp, Tp), az_vec: (B, 2) [cos, sin] -> CRM (B, 4, Fp, Tp)."""
        cond = self.cond_mlp(az_vec)
        e1 = self.enc1(self.stem(feat), cond)
        e2 = self.enc2(self.down1(e1), cond)
        e3 = self.enc3(self.down2(e2), cond)
        b = self.bot2(self.bot1(self.down3(e3), cond), cond)

        d3 = self.up3(F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False))
        d3 = self.dec3(self.red3(torch.cat([d3, e3], dim=1)), cond)

        d2 = self.up2(F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False))
        d2 = self.dec2(self.red2(torch.cat([d2, e2], dim=1)), cond)

        d1 = self.up1(F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False))
        d1 = self.dec1(self.red1(torch.cat([d1, e1], dim=1)), cond)

        return 2.0 * torch.tanh(self.out_conv(F.silu(self.out_norm(d1))))


class SpatialTSE(nn.Module):
    """End-to-end 32 kHz stereo + target azimuth -> extracted mono waveform module."""

    def __init__(self, chans: tuple[int, int, int, int] = (32, 64, 128, 192)):
        super().__init__()
        self.unet = SpatialTSEUNet(chans=chans)
        self.register_buffer("window", torch.hann_window(N_FFT, periodic=True))

    def stft_features(self, stereo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        """stereo: (B, 2, N) -> (feat_pad (B,6,Fp,Tp), z_l, z_r, orig_f, orig_t)."""
        b, _, n = stereo.shape
        x = stereo.reshape(b * 2, n).float()
        spec = torch.stft(
            x, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT,
            window=self.window, center=True, return_complex=True,
        )
        _, nf, nt = spec.shape
        spec = spec.view(b, 2, nf, nt)
        z_l, z_r = spec[:, 0], spec[:, 1]
        cross = z_r * torch.conj(z_l)
        mag = cross.abs() + 1e-6
        cos_ipd = cross.real / mag
        sin_ipd = cross.imag / mag
        feat = torch.stack([z_l.real, z_l.imag, z_r.real, z_r.imag, cos_ipd, sin_ipd], dim=1)
        pf = (8 - (nf % 8)) % 8
        pt = (8 - (nt % 8)) % 8
        if pf or pt:
            feat = F.pad(feat, (0, pt, 0, pf))
        return feat, z_l, z_r, nf, nt

    def apply_crm_istft(
        self, crm_pad: torch.Tensor, z_l: torch.Tensor, z_r: torch.Tensor, nf: int, nt: int, n_samples: int
    ) -> torch.Tensor:
        crm = crm_pad[:, :, :nf, :nt].float()
        m_l = torch.complex(crm[:, 0], crm[:, 1])
        m_r = torch.complex(crm[:, 2], crm[:, 3])
        z_out = m_l * z_l + m_r * z_r
        return torch.istft(
            z_out, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT,
            window=self.window, center=True, length=n_samples,
        )

    def forward(self, stereo: torch.Tensor, az_deg: torch.Tensor) -> torch.Tensor:
        """stereo: (B, 2, N), az_deg: (B,) degrees -> extracted mono (B, N)."""
        feat, z_l, z_r, nf, nt = self.stft_features(stereo)
        rad = torch.deg2rad(az_deg.float().clamp(-90.0, 90.0))
        az_vec = torch.stack([torch.cos(rad), torch.sin(rad)], dim=-1)
        crm = self.unet(feat.to(next(self.unet.parameters()).dtype), az_vec.to(next(self.unet.parameters()).dtype))
        return self.apply_crm_istft(crm, z_l, z_r, nf, nt, stereo.shape[-1])


class Adapter:
    """Real-time SpatialTSE separator (`extract_batch(stereo, sr, azimuths)`)."""

    name = "spatial_tse (FiLM 2D CRM UNet)"

    def __init__(self, device: str = "cuda", ckpt_path: Path | None = None, use_cuda_graph: bool = True):
        self.device = torch.device(device)
        resolved = resolve_ckpt(ckpt_path)
        ck = torch.load(resolved, map_location="cpu", weights_only=True)
        chans = tuple(ck.get("chans", (32, 64, 128, 192)))
        self.model = SpatialTSE(chans=chans)
        self.model.load_state_dict(ck["state"])
        self.model.to(self.device).eval().requires_grad_(False)

        self.amp_dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        self._resamplers: dict[int, AT.Resample] = {}
        self._graphs: dict[int, tuple] = {}
        if self.device.type == "cuda" and use_cuda_graph:
            self._init_cuda_graphs()

    def _init_cuda_graphs(self) -> None:
        try:
            probe_stereo = torch.zeros((1, 2, TARGET_SAMPLES), dtype=torch.float32, device=self.device)
            feat, _, _, _, _ = self.model.stft_features(probe_stereo)
            _, _, fp, tp = feat.shape
            for k in (1, 2, 3):
                s_feat = torch.zeros((k, 6, fp, tp), dtype=self.amp_dtype, device=self.device)
                s_az = torch.zeros((k, 2), dtype=self.amp_dtype, device=self.device)
                s_crm = torch.zeros((k, 4, fp, tp), dtype=self.amp_dtype, device=self.device)
                with torch.no_grad():
                    for _ in range(3):
                        with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                            s_crm.copy_(self.model.unet(s_feat, s_az))
                    torch.cuda.synchronize(self.device)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                            s_crm.copy_(self.model.unet(s_feat, s_az))
                self._graphs[k] = (g, s_feat, s_az, s_crm)
        except Exception:
            self._graphs.clear()

    def _prep_stereo_32k(self, audio, sr: int) -> torch.Tensor:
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

    @torch.no_grad()
    def extract_batch(self, audio, sr: int, azimuths: list[float]) -> list[np.ndarray]:
        """Extract one (32000, 1) float32 mono waveform per requested azimuth in [-90, 90]."""
        if not azimuths:
            return []
        st_one = self._prep_stereo_32k(audio, sr)  # (2, 32000)
        k = len(azimuths)
        feat1, z_l1, z_r1, nf, nt = self.model.stft_features(st_one.unsqueeze(0))
        feat = feat1.expand(k, -1, -1, -1).contiguous()
        z_l = z_l1.expand(k, -1, -1)
        z_r = z_r1.expand(k, -1, -1)
        az_t = torch.tensor([float(np.clip(a, -90.0, 90.0)) for a in azimuths], dtype=torch.float32, device=self.device)
        rad = torch.deg2rad(az_t)
        az_vec = torch.stack([torch.cos(rad), torch.sin(rad)], dim=-1)

        if k in self._graphs and tuple(feat.shape[2:]) == tuple(self._graphs[k][1].shape[2:]):
            g, s_feat, s_az, s_crm = self._graphs[k]
            s_feat.copy_(feat.to(self.amp_dtype))
            s_az.copy_(az_vec.to(self.amp_dtype))
            g.replay()
            crm = s_crm
        else:
            ctx = torch.amp.autocast("cuda", dtype=self.amp_dtype) if self.device.type == "cuda" else nullcontext()
            with ctx:
                crm = self.model.unet(feat, az_vec)
        wavs = self.model.apply_crm_istft(crm, z_l, z_r, nf, nt, TARGET_SAMPLES).cpu().numpy()
        return [wavs[i, :, None].astype(np.float32, copy=False) for i in range(k)]
