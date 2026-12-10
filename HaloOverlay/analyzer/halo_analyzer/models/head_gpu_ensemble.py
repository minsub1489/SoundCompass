"""High-accuracy GPU dual-backbone classifier (fine-tuned EfficientAT mn10 + fine-tuned CLAP HTSAT).

Loads fine-tuned checkpoints from HaloOverlay/training/weights/{efficientat_mn10_ft.pt,clap_general_ft.pt}
combined with the compact bundled GatedFusionHead (weights/gpu_ensemble_ft.pt, 5.0 MB).
Falls back cleanly to base mn10_as + CLAP + bundled weights/fusion_clap_eat.pt if fine-tuned
backbone checkpoints are not present on disk.

Supports predict(), predict_batch(), and FP16/BF16 CUDA Graphs for ~6 ms k=1 / ~9 ms k=3 GPU inference.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as AT

from .efficientat.model import get_model
from .efficientat.preprocess import AugmentMelSTFT
from .head_clap_general_game import _load_clap, head_model as clap_head_model

EAT_SR = 32000
CLAP_SR = 48000
CLAP_MAX_SAMPLES = 480000

WEIGHTS_DIR = Path(__file__).parent / "weights"
ENSEMBLE_HEAD = WEIGHTS_DIR / "gpu_ensemble_ft.pt"
FALLBACK_HEAD = WEIGHTS_DIR / "fusion_clap_eat.pt"
DEFAULT_FT_DIR = Path(__file__).resolve().parents[4] / "HaloOverlay" / "training" / "weights"


def _eat_head_model(dim: int, n_classes: int) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Dropout(0.2),
        nn.Linear(dim, 256),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(256, n_classes),
    )


class _GatedFusionHead(nn.Module):
    def __init__(self, dim_clap: int = 512, dim_eat: int = 960, hidden: int = 384, n_classes: int = 16):
        super().__init__()
        self.ln_clap = nn.LayerNorm(dim_clap)
        self.ln_eat = nn.LayerNorm(dim_eat)
        self.proj_clap = nn.Sequential(nn.Linear(dim_clap, hidden), nn.GELU(), nn.Dropout(0.15))
        self.proj_eat = nn.Sequential(nn.Linear(dim_eat, hidden), nn.GELU(), nn.Dropout(0.15))
        self.gate = nn.Sequential(nn.Linear(hidden * 2, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 2))
        self.fuse_proj = nn.Linear(hidden * 2, hidden)
        self.norm_mid = nn.LayerNorm(hidden)
        self.res_block = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden, hidden),
        )
        self.out_norm = nn.LayerNorm(hidden)
        self.drop_out = nn.Dropout(0.2)
        self.classifier = nn.Linear(hidden, n_classes)

    def forward(self, x_clap: torch.Tensor, x_eat: torch.Tensor) -> torch.Tensor:
        hc = self.proj_clap(self.ln_clap(x_clap))
        he = self.proj_eat(self.ln_eat(x_eat))
        cat = torch.cat([hc, he], dim=-1)
        w = torch.softmax(self.gate(cat), dim=-1)
        gated = w[:, 0:1] * hc + w[:, 1:2] * he
        h = self.norm_mid(gated + 0.5 * self.fuse_proj(cat))
        h = self.out_norm(h + self.res_block(h))
        return self.classifier(self.drop_out(h))


class _ClapGpuFrontend(nn.Module):
    def __init__(self, mel_filters_slaney: np.ndarray):
        super().__init__()
        self.register_buffer("window", torch.hann_window(1024, periodic=False))
        self.register_buffer("melW", torch.from_numpy(np.ascontiguousarray(mel_filters_slaney, dtype=np.float32)))

    def forward(self, wavs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n = wavs.shape
        is_longer = torch.full((b, 1), n > CLAP_MAX_SAMPLES, dtype=torch.bool, device=wavs.device)
        if n < CLAP_MAX_SAMPLES:
            reps = (CLAP_MAX_SAMPLES + n - 1) // n
            x10 = wavs.repeat(1, reps)[:, :CLAP_MAX_SAMPLES]
        else:
            x10 = wavs[:, :CLAP_MAX_SAMPLES]
        spec = torch.stft(
            x10, n_fft=1024, hop_length=480, win_length=1024,
            window=self.window, center=True, pad_mode="reflect", return_complex=True,
        )
        power = spec.real ** 2 + spec.imag ** 2
        mel = torch.matmul(power.transpose(1, 2), self.melW)
        db = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
        return db.unsqueeze(1), is_longer


class Adapter:
    """High-accuracy GPU classifier combining fine-tuned EfficientAT mn10 and CLAP larger_general."""

    name = "gpu_ensemble_ft (CLAP_ft + EfficientAT_ft)"

    def __init__(
        self,
        device: str = "cuda",
        use_cuda_graph: bool = True,
        use_finetuned: bool = True,
        ft_dir: Path | None = None,
    ):
        from transformers import ClapModel, ClapProcessor

        self.device = torch.device(device)
        ft_base = Path(ft_dir) if ft_dir is not None else DEFAULT_FT_DIR
        eat_ft_ckpt = ft_base / "efficientat_mn10_ft.pt"
        clap_ft_ckpt = ft_base / "clap_general_ft.pt"
        self.is_finetuned = bool(
            use_finetuned and ENSEMBLE_HEAD.is_file() and eat_ft_ckpt.is_file() and clap_ft_ckpt.is_file()
        )

        self.eat = get_model(width_mult=1.0, pretrained_name="mn10_as")
        self.eat_mel = AugmentMelSTFT(n_mels=128, sr=EAT_SR, win_length=800, hopsize=320)
        proc, clap = _load_clap(ClapModel, ClapProcessor)
        self.clap_fe = _ClapGpuFrontend(proc.feature_extractor.mel_filters_slaney)
        self.clap = clap

        if self.is_finetuned:
            ck_ens = torch.load(ENSEMBLE_HEAD, map_location="cpu", weights_only=True)
            ck_eat = torch.load(eat_ft_ckpt, map_location="cpu", weights_only=True)
            ck_clap = torch.load(clap_ft_ckpt, map_location="cpu", weights_only=True)
            self.classes = list(ck_ens["classes"])
            self.mode = ck_ens.get("mode", "fusion")
            self.w_clap = float(ck_ens.get("w_clap", 0.6))
            th_map = ck_ens.get("class_thresholds", {})
            self.thresholds = np.array([float(th_map.get(c, 0.5)) for c in self.classes], dtype=np.float32)

            self.eat.load_state_dict(ck_eat["backbone_state"])
            self.eat_head = _eat_head_model(ck_eat["dim"], len(self.classes))
            self.eat_head.load_state_dict(ck_eat["head_state"])

            self.clap_head = clap_head_model(ck_clap["dim"], len(self.classes))
            trainable = nn.ModuleList([
                self.clap.audio_model.audio_encoder.layers[2],
                self.clap.audio_model.audio_encoder.layers[3],
                self.clap.audio_model.audio_encoder.norm,
                self.clap.audio_projection,
                self.clap_head,
            ])
            trainable.load_state_dict(ck_clap["trainable_state"])

            self.fusion_head = _GatedFusionHead(512, 960, int(ck_ens.get("hidden", 384)), len(self.classes))
            self.fusion_head.load_state_dict(ck_ens["fusion_state"])
        else:
            if not FALLBACK_HEAD.is_file():
                raise FileNotFoundError(f"Missing bundled fallback weights: {FALLBACK_HEAD}")
            ck_fb = torch.load(FALLBACK_HEAD, map_location="cpu", weights_only=True)
            self.classes = list(ck_fb["classes"])
            self.mode = "fusion"
            self.w_clap = 0.6
            self.thresholds = np.full(len(self.classes), 0.5, dtype=np.float32)
            self.eat_head = _eat_head_model(960, len(self.classes))
            self.clap_head = clap_head_model(512, len(self.classes))
            self.fusion_head = _GatedFusionHead(
                int(ck_fb.get("dim_clap", 512)),
                int(ck_fb.get("dim_eat", 960)),
                int(ck_fb.get("hidden", 384)),
                len(self.classes),
            )
            self.fusion_head.load_state_dict(ck_fb["state"])
            self.name = "fusion_clap_eat (base backbones fallback)"

        for mod in (self.eat, self.eat_mel, self.eat_head, self.clap_fe, self.clap, self.clap_head, self.fusion_head):
            mod.to(self.device).eval().requires_grad_(False)

        self._res32: dict[int, AT.Resample] = {}
        self._res48: dict[int, AT.Resample] = {}
        self._eat_graphs: dict[int, tuple] = {}
        self._clap_graphs: dict[int, tuple] = {}
        self.amp_clap = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float32
        )
        if self.device.type == "cuda" and use_cuda_graph:
            self._init_cuda_graphs()

    def _init_cuda_graphs(self) -> None:
        try:
            self.eat.half()
            for k in (1, 2, 3, 4):
                s_in = torch.zeros((k, 1, 128, 1000), dtype=torch.float16, device=self.device)
                s_feat = torch.zeros((k, 960), dtype=torch.float32, device=self.device)
                s_lg = torch.zeros((k, len(self.classes)), dtype=torch.float32, device=self.device)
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
        except Exception:
            self._eat_graphs.clear()
            self.eat.float()

        try:
            for k in (1, 2, 3, 4):
                s_in = torch.zeros((k, 1, 1001, 64), dtype=torch.float32, device=self.device)
                s_il = torch.zeros((k, 1), dtype=torch.bool, device=self.device)
                s_emb = torch.zeros((k, 512), dtype=torch.float32, device=self.device)
                s_lg = torch.zeros((k, len(self.classes)), dtype=torch.float32, device=self.device)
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
        except Exception:
            self._clap_graphs.clear()

    def _prep_pair(self, audios, sr: int) -> tuple[torch.Tensor, torch.Tensor]:
        t32, t48 = [], []
        for audio in audios:
            arr = np.asarray(audio, dtype=np.float32)
            if arr.ndim == 2:
                arr = arr.mean(axis=1)
            elif arr.ndim != 1:
                raise ValueError(f"expected 1D or 2D audio, got shape {arr.shape}")
            t = torch.from_numpy(np.ascontiguousarray(arr)).to(self.device)
            if sr != EAT_SR:
                r32 = self._res32.get(sr)
                if r32 is None:
                    r32 = AT.Resample(sr, EAT_SR).to(self.device)
                    self._res32[sr] = r32
                w32 = r32(t[None])[0]
            else:
                w32 = t
            t32.append(F.pad(w32, (0, max(0, 10 * EAT_SR - w32.shape[0]))))
            if sr != CLAP_SR:
                r48 = self._res48.get(sr)
                if r48 is None:
                    r48 = AT.Resample(sr, CLAP_SR).to(self.device)
                    self._res48[sr] = r48
                w48 = r48(t[None])[0]
            else:
                w48 = t
            t48.append(w48)
        b32 = torch.stack(t32, dim=0)
        max48 = max(x.shape[0] for x in t48)
        b48 = torch.stack([F.pad(x, (0, max48 - x.shape[0])) for x in t48], dim=0)
        return b32, b48

    def _format(self, p: np.ndarray) -> list[dict]:
        order = np.argsort(-p)
        picks = [int(order[0])] + [int(i) for i in order[1:3] if p[i] >= self.thresholds[i]]
        scores = {c: float(v) for c, v in zip(self.classes, p)}
        return [{"class": self.classes[i], "scores": scores, "azimuth": None, "distance": None} for i in picks]

    @torch.no_grad()
    def predict_probs_batch(self, audios, sr: int) -> np.ndarray:
        if not audios:
            return np.zeros((0, len(self.classes)), dtype=np.float32)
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
            inp = mel_eat.half() if self._eat_graphs else mel_eat
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    _, fe = self.eat(inp)
            else:
                _, fe = self.eat(inp)
            f_eat = fe.float()
            lg_eat = self.eat_head(f_eat)

        if k in self._clap_graphs and not bool(il_c.any().item()):
            g, s_in, s_il, s_emb, s_lg = self._clap_graphs[k]
            s_in.copy_(feat_c)
            s_il.copy_(il_c)
            g.replay()
            f_clap, lg_clap = s_emb.clone(), s_lg.clone()
        else:
            if self.device.type == "cuda" and self.amp_clap == torch.bfloat16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = self.clap.get_audio_features(input_features=feat_c, is_longer=il_c)
                    f_clap = F.normalize((out if torch.is_tensor(out) else out.pooler_output).float(), dim=-1)
            else:
                out = self.clap.get_audio_features(input_features=feat_c, is_longer=il_c)
                f_clap = F.normalize((out if torch.is_tensor(out) else out.pooler_output).float(), dim=-1)
            lg_clap = self.clap_head(f_clap)

        if self.mode == "blend":
            logits = self.w_clap * lg_clap + (1.0 - self.w_clap) * lg_eat
        else:
            logits = self.fusion_head(f_clap, f_eat)
        return torch.sigmoid(logits).cpu().numpy()

    @torch.no_grad()
    def predict_batch(self, audios, sr: int) -> list[list[dict]]:
        return [self._format(p) for p in self.predict_probs_batch(audios, sr)]

    @torch.no_grad()
    def predict(self, audio, sr: int) -> list[dict]:
        return self.predict_batch([audio], sr)[0]
