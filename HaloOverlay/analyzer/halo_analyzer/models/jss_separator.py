"""Joint Separation-SED (`jss_separator`, #4B): Stereo-aware SuDoRM-RF 3-Stem + Shared Stem-Activity SED.

Initializes separator from `neural_sep_3stem.pt` and adds a Frozen-BN `mn10_as` semantic backbone
with a Stem-Activity Gate + 16-class SED head trained jointly with PIT SI-SDR + MR-STFT + Stem SED.
"""
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as AT

from .efficientat.model import get_model
from .efficientat.preprocess import AugmentMelSTFT
from .head_efficientat_mn10_game import HEAD as GAME_HEAD
from .neural_separator import SR, TARGET_SAMPLES, SuDoRMRF3Stem

BUNDLED_CKPT = Path(__file__).parent / "weights" / "jss_sep_sed.pt"
FALLBACK_CKPT = Path(__file__).resolve().parents[4] / "HaloOverlay" / "training" / "weights" / "jss_sep_sed.pt"


class JointSepSEDModel(nn.Module):
    """Joint 3-stem SuDoRM-RF separator + Frozen-BN mn10_as stem-activity-gated classifier."""

    def __init__(self, classes: list[str], use_pretrained_eat: bool = True):
        super().__init__()
        self.classes = list(classes)
        n_cls = len(self.classes)
        self.sep = SuDoRMRF3Stem()
        self.mel = AugmentMelSTFT(n_mels=128, sr=SR, win_length=800, hopsize=320)
        self.eat = get_model(width_mult=1.0, pretrained_name=("mn10_as" if use_pretrained_eat else None))
        self.act_head = nn.Sequential(nn.LayerNorm(960), nn.Linear(960, 128), nn.GELU(), nn.Linear(128, 1))
        self.sed_head = nn.Sequential(
            nn.LayerNorm(960),
            nn.Dropout(0.2),
            nn.Linear(960, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, n_cls),
        )

    def freeze_eat_bn(self) -> None:
        for m in self.eat.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
                m.requires_grad_(False)

    def classify_mono_batch(self, mono: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """mono: (M, L) float32 -> (act_logits (M, 1), sed_logits (M, C))."""
        with torch.no_grad():
            mel = self.mel(mono.float()).unsqueeze(1)
        _, feat = self.eat(mel)
        f = feat.float()
        return self.act_head(f), self.sed_head(f)

    def forward(self, stereo: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """stereo: (B, 2, L) -> (stems (B,3,L), stem_act (B,3,1), stem_sed (B,3,C), mix_act (B,1), mix_sed (B,C))."""
        b, _, n = stereo.shape
        with torch.amp.autocast("cuda", enabled=False):
            stems = self.sep(stereo.float())  # (B, 3, L) keep separator FP32 for exact mixture consistency
        mono_mix = 0.5 * (stereo[:, 0] + stereo[:, 1])  # (B, L)
        all_wavs = torch.cat([stems.reshape(b * 3, n), mono_mix], dim=0)  # (B*4, L)
        act_lg, sed_lg = self.classify_mono_batch(all_wavs)
        n_s = b * 3
        return (
            stems,
            act_lg[:n_s].view(b, 3, 1),
            sed_lg[:n_s].view(b, 3, len(self.classes)),
            act_lg[n_s:],
            sed_lg[n_s:],
        )


def _resolve_ckpt(ckpt_path: Path | None) -> Path:
    if ckpt_path is not None:
        p = Path(ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(f"JSS checkpoint not found: {p}")
        return p
    for cand in (BUNDLED_CKPT, FALLBACK_CKPT):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Missing jss_sep_sed.pt; checked {BUNDLED_CKPT} and {FALLBACK_CKPT}")


class JointSeparatorSED:
    """Drop-in neural separator (`separate`) plus joint stem-gated SED (`separate_and_classify`)."""

    def __init__(self, device: str = "cuda", ckpt_path: Path | None = None):
        self.device = torch.device(device)
        resolved = _resolve_ckpt(ckpt_path)
        ck = torch.load(resolved, map_location="cpu", weights_only=True)
        self.classes = list(ck.get("classes") or torch.load(GAME_HEAD, map_location="cpu", weights_only=True)["classes"])
        self.act_threshold = float(ck.get("act_threshold", 0.35))
        self.model = JointSepSEDModel(self.classes, use_pretrained_eat=False)
        self.model.load_state_dict(ck["state"])
        self.model.to(self.device).eval().requires_grad_(False)
        self.model.freeze_eat_bn()
        self._resamplers: dict[int, AT.Resample] = {}
        self.amp_dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float16
        )

    def _prep_stereo(self, audio: np.ndarray, sr: int) -> tuple[torch.Tensor, int]:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.stack([arr, arr], axis=1)
        elif arr.ndim == 2 and arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.ndim == 2 and arr.shape[1] > 2:
            arr = arr[:, :2]
        xt = torch.from_numpy(np.ascontiguousarray(arr.T)).to(self.device)
        if sr != SR:
            r = self._resamplers.get(sr)
            if r is None:
                r = AT.Resample(sr, SR).to(self.device)
                self._resamplers[sr] = r
            xt = r(xt)
        orig_len = xt.shape[-1]
        if orig_len < TARGET_SAMPLES:
            xt = F.pad(xt, (0, TARGET_SAMPLES - orig_len))
        elif orig_len > TARGET_SAMPLES:
            xt = xt[:, -TARGET_SAMPLES:]
        return xt.unsqueeze(0), orig_len

    @torch.no_grad()
    def separate_and_classify(
        self, audio: np.ndarray, sr: int
    ) -> tuple[list[np.ndarray], list[dict[str, float]], dict[str, float]]:
        xb, orig_len = self._prep_stereo(audio, sr)
        ctx = torch.amp.autocast("cuda", dtype=self.amp_dtype) if self.device.type == "cuda" else nullcontext()
        with ctx:
            stems_t, stem_act_lg, stem_sed_lg, _, mix_sed_lg = self.model(xb)

        stems_np = stems_t[0, :, :min(orig_len, TARGET_SAMPLES)].float().cpu().numpy()
        act_p = torch.sigmoid(stem_act_lg[0, :, 0].float()).cpu().numpy()
        sed_p = torch.sigmoid(stem_sed_lg[0].float()).cpu().numpy()
        mix_p = torch.sigmoid(mix_sed_lg[0].float()).cpu().numpy()
        mix_rms = float(np.sqrt(np.mean((0.5 * (audio[:, 0] + audio[:, 1])) ** 2))) if audio.ndim == 2 and audio.shape[1] >= 2 else float(np.sqrt(np.mean(audio ** 2)))

        active_stems: list[np.ndarray] = []
        stem_scores: list[dict[str, float]] = []
        for k in range(3):
            s = stems_np[k]
            s_rms = float(np.sqrt(np.mean(s ** 2)))
            gate = float(act_p[k])
            if gate < self.act_threshold or s_rms < max(1e-4, 0.05 * mix_rms):
                # Suppress empty / residual noise stem scores cleanly
                continue
            active_stems.append(s[:, None].astype(np.float32))
            stem_scores.append({c: float(sed_p[k, j] * gate) for j, c in enumerate(self.classes)})

        mix_scores = {c: float(mix_p[j]) for j, c in enumerate(self.classes)}
        return active_stems, stem_scores, mix_scores

    @torch.no_grad()
    def separate(self, audio: np.ndarray, sr: int) -> list[np.ndarray]:
        stems, _, _ = self.separate_and_classify(audio, sr)
        if stems:
            return stems
        # Graceful fallback if all stems fell below gate
        xb, orig_len = self._prep_stereo(audio, sr)
        with (torch.amp.autocast("cuda", dtype=self.amp_dtype) if self.device.type == "cuda" else nullcontext()):
            stems_t = self.model.sep(xb)
        arr = stems_t[0, :, :min(orig_len, TARGET_SAMPLES)].float().cpu().numpy()
        return [arr[k, :, None].astype(np.float32) for k in range(3) if float(np.sqrt(np.mean(arr[k] ** 2))) > 1e-4]
