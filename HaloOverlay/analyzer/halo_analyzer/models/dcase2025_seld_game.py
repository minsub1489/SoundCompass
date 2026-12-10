"""Fine-tuned DCASE 2025 stereo SELD spatial + class adapter for game audio.

Trained on 6,000 stereo game scenes (HaloOverlay/training/diagnosis/train_phase3_seld.py) from the DCASE 2025
SELDnet stereo baseline. Outputs predicted class, azimuth (deg, 0=front, +90=right), and distance (m),
plus per-class activity scores so it can serve as --spatial dcase2025_seld_game or joint SELD.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF
import torchaudio.transforms as AT

SR = 24000
TRACKS = 3
BUNDLED_CKPT = Path(__file__).parent / "weights" / "dcase2025_seld_game.pt"
FALLBACK_CKPT = Path(__file__).resolve().parents[4] / "HaloOverlay" / "training" / "weights" / "dcase2025_seld_game.pt"


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1,
                 padding: int = 1, pool_size: tuple[int, int] = (5, 4), dropout: float = 0.05):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(pool_size)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn(self.conv(x)))
        x = self.pool(x)
        return self.dropout(x)


class SELDNetGame(nn.Module):
    """Stereo Conv-BiGRU-MHSA network predicting Multi-ACCDOA + distance for 16 game classes."""

    def __init__(self, params: dict, n_classes: int):
        super().__init__()
        self.params = dict(params)
        self.n_classes = n_classes
        self.conv_blocks = nn.ModuleList()
        for conv_cnt in range(params["nb_conv_blocks"]):
            self.conv_blocks.append(
                _ConvBlock(
                    in_channels=params["nb_conv_filters"] if conv_cnt else 2,
                    out_channels=params["nb_conv_filters"],
                    pool_size=(params["t_pool_size"][conv_cnt], params["f_pool_size"][conv_cnt]),
                    dropout=params["dropout"],
                )
            )
        self.gru_input_dim = params["nb_conv_filters"] * int(np.floor(params["nb_mels"] / np.prod(params["f_pool_size"])))
        self.gru = nn.GRU(
            input_size=self.gru_input_dim,
            hidden_size=params["rnn_size"],
            num_layers=params["nb_rnn_layers"],
            batch_first=True,
            dropout=params["dropout"],
            bidirectional=True,
        )
        self.mhsa_layers = nn.ModuleList([
            nn.MultiheadAttention(
                embed_dim=params["rnn_size"],
                num_heads=params["nb_attn_heads"],
                dropout=params["dropout"],
                batch_first=True,
            )
            for _ in range(params["nb_self_attn_layers"])
        ])
        self.layer_norms = nn.ModuleList([nn.LayerNorm(params["rnn_size"]) for _ in range(params["nb_self_attn_layers"])])
        self.fnn_list = nn.ModuleList()
        for fc_cnt in range(params["nb_fnn_layers"]):
            self.fnn_list.append(
                nn.Linear(params["fnn_size"] if fc_cnt else params["rnn_size"], params["fnn_size"], bias=True)
            )
        self.output_dim = TRACKS * 3 * n_classes
        self.fnn_list.append(
            nn.Linear(params["fnn_size"] if params["nb_fnn_layers"] else params["rnn_size"], self.output_dim, bias=True)
        )
        self.doa_act = nn.Tanh()
        self.dist_act = nn.ReLU()

    def forward(self, audio_feat: torch.Tensor) -> torch.Tensor:
        x = audio_feat
        for conv_block in self.conv_blocks:
            x = conv_block(x)
        x = x.transpose(1, 2).contiguous()
        x = x.view(x.shape[0], x.shape[1], -1).contiguous()
        x, _ = self.gru(x)
        x = torch.tanh(x)
        x = x[:, :, x.shape[-1] // 2:] * x[:, :, :x.shape[-1] // 2]
        for mhsa, ln in zip(self.mhsa_layers, self.layer_norms):
            xin = x
            x, _ = mhsa(xin, xin, xin)
            x = ln(x + xin)
        for fc in self.fnn_list[:-1]:
            x = fc(x)
        pred = self.fnn_list[-1](x)
        pred = pred.reshape(pred.size(0), pred.size(1), TRACKS, 3, self.n_classes)
        doa_pred = self.doa_act(pred[:, :, :, 0:2, :])
        dist_pred = self.dist_act(pred[:, :, :, 2:3, :])
        return torch.cat((doa_pred, dist_pred), dim=3)


def _resolve_ckpt(ckpt_path: Path | None) -> Path:
    if ckpt_path is not None:
        p = Path(ckpt_path)
        if not p.is_file():
            raise FileNotFoundError(f"SELD checkpoint not found: {p}")
        return p
    for candidate in (BUNDLED_CKPT, FALLBACK_CKPT):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Missing dcase2025_seld_game weights; checked {BUNDLED_CKPT} and {FALLBACK_CKPT}"
    )


class Adapter:
    """Fine-tuned DCASE 2025 stereo SELD spatial/class adapter."""

    name = "dcase2025_seld_game (fine-tuned stereo SELD)"

    def __init__(self, device: str = "cuda", ckpt_path: Path | None = None, act_thresh: float = 0.35):
        self.device = torch.device(device)
        self.act_thresh = float(act_thresh)
        resolved = _resolve_ckpt(ckpt_path)
        ck = torch.load(resolved, map_location="cpu", weights_only=True)
        self.classes = list(ck["classes"])
        self.model = SELDNetGame(ck["params"], n_classes=len(self.classes))
        self.model.load_state_dict(ck["state"])
        self.model.to(self.device).eval().requires_grad_(False)
        self.window = torch.hann_window(960, periodic=True, device=self.device)
        self.melW = AF.melscale_fbanks(
            n_freqs=513, f_min=0.0, f_max=SR / 2.0, n_mels=64,
            sample_rate=SR, norm="slaney", mel_scale="slaney",
        ).T.to(device=self.device, dtype=torch.float32)
        self._resamplers: dict[int, AT.Resample] = {}

    def _to_stereo_24k(self, audio, sr: int) -> torch.Tensor:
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
        xt = torch.from_numpy(np.ascontiguousarray(arr.T)).to(self.device)
        if sr != SR:
            resampler = self._resamplers.get(sr)
            if resampler is None:
                resampler = AT.Resample(sr, SR).to(self.device)
                self._resamplers[sr] = resampler
            xt = resampler(xt)
        if xt.shape[-1] < SR:
            xt = F.pad(xt, (0, SR - xt.shape[-1]))
        elif xt.shape[-1] > SR:
            xt = xt[:, -SR:]
        return xt

    @torch.no_grad()
    def predict(self, audio, sr: int) -> list[dict]:
        xt = self._to_stereo_24k(audio, sr)
        spec = torch.stft(
            xt, n_fft=1024, hop_length=480, win_length=960, window=self.window,
            center=True, pad_mode="constant", return_complex=True,
        )
        mel = torch.matmul(self.melW, spec.real ** 2 + spec.imag ** 2)
        db = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
        db = torch.maximum(db, db.max() - 80.0)
        feat = db.transpose(1, 2).unsqueeze(0)  # (1, 2, 51, 64)
        out = self.model(feat)[0].cpu().numpy()  # (T, 3, 3, C)

        act = np.hypot(out[:, :, 0, :], out[:, :, 1, :])
        mean_act = act.mean(axis=0)
        cls_scores = np.clip(mean_act.max(axis=0), 0.0, 1.0)
        scores = {c: float(s) for c, s in zip(self.classes, cls_scores)}

        picks = [tuple(i) for i in np.argwhere(mean_act > self.act_thresh)]
        if not picks:
            picks = [np.unravel_index(int(np.argmax(mean_act)), mean_act.shape)]
        picks = sorted(picks, key=lambda tc: -mean_act[tc])[:TRACKS]

        preds = []
        for t, c in picks:
            w = act[:, t, c]
            x = float((out[:, t, 0, c] * w).sum())
            y = float((out[:, t, 1, c] * w).sum())
            d = float(max(0.0, (out[:, t, 2, c] * w).sum() / max(float(w.sum()), 1e-9)))
            az = float(np.degrees(np.arctan2(y, x)))
            preds.append({
                "class": self.classes[int(c)],
                "scores": scores,
                "azimuth": az,
                "distance": d,
            })
        return preds
