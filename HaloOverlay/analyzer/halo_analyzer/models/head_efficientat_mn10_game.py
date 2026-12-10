"""EfficientAT mn10 (AudioSet) embedding + a head trained on the public scenes plus UE game sounds
(HaloOverlay/training/diagnosis/train_game_head.py). Class only: the top class, plus up to two more over 0.5.

The head (weights/efficientat_mn10_game.pt, 1 MB) is in the repository. The mn10 backbone (20 MB) is downloaded once
from the EfficientAT GitHub release into the torch hub cache on first use.
"""
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torchaudio.transforms as AT

from .efficientat.model import get_model
from .efficientat.preprocess import AugmentMelSTFT

HEAD = Path(__file__).parent / "weights" / "efficientat_mn10_game.pt"
SR = 32000


class _BaseEfficientATAdapter:
    """Shared EfficientAT mn10 embedding + MLP head adapter with optional FP16 CUDA Graphs."""

    name = "efficientat_mn10 + game-data head"

    def __init__(
        self,
        head_path: Path = HEAD,
        device: str = "cuda",
        use_cuda_graph: bool = True,
        pad_seconds: float | None = 10.0,
    ):
        self.device = torch.device(device)
        self.model = get_model(width_mult=1.0, pretrained_name="mn10_as").to(self.device).eval().requires_grad_(False)
        self.mel = AugmentMelSTFT(n_mels=128, sr=SR, win_length=800, hopsize=320).to(self.device).eval().requires_grad_(False)
        ck = torch.load(head_path, map_location="cpu", weights_only=True)
        self.classes = ck["classes"]
        if pad_seconds is None:
            pad_seconds = float(ck.get("crop_s", 1.0))
        self.pad_seconds = float(pad_seconds)
        self._target_samples = int(round(self.pad_seconds * SR))
        # same layers as HaloOverlay/training/train_head.py head_model
        self.head = torch.nn.Sequential(
            torch.nn.LayerNorm(ck["dim"]),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(ck["dim"], 256),
            torch.nn.GELU(),
            torch.nn.Dropout(0.2),
            torch.nn.Linear(256, len(self.classes)),
        )
        self.head.load_state_dict(ck["state"])
        self.head.to(self.device).eval().requires_grad_(False)
        self._resamplers: dict[int, AT.Resample] = {}
        self._cuda_graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = {}
        self._graph_mel_shape: tuple[int, int] | None = None
        if self.device.type == "cuda" and use_cuda_graph:
            self._init_cuda_graphs()

    def _init_cuda_graphs(self) -> None:
        try:
            with torch.no_grad():
                probe = self.mel(torch.zeros((1, self._target_samples), device=self.device))
            mel_h, mel_t = int(probe.shape[1]), int(probe.shape[2])
            self._graph_mel_shape = (mel_h, mel_t)
            self.model.half()
            for k in (1, 2, 3, 4):
                static_in = torch.zeros((k, 1, mel_h, mel_t), dtype=torch.float16, device=self.device)
                static_out = torch.zeros((k, len(self.classes)), dtype=torch.float32, device=self.device)
                with torch.no_grad():
                    for _ in range(3):
                        _, feat = self.model(static_in)
                        static_out.copy_(torch.sigmoid(self.head(feat.float())))
                    torch.cuda.synchronize(self.device)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        _, feat = self.model(static_in)
                        static_out.copy_(torch.sigmoid(self.head(feat.float())))
                self._cuda_graphs[k] = (graph, static_in, static_out)
        except Exception:
            self._cuda_graphs.clear()
            self._graph_mel_shape = None
            self.model.float()

    def _prep(self, audio, sr: int) -> torch.Tensor:
        arr = np.asarray(audio, np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        elif arr.ndim != 1:
            raise ValueError(f"expected 1D or 2D audio, got shape {arr.shape}")
        x = torch.from_numpy(np.ascontiguousarray(arr))[None].to(self.device)
        if sr != SR:
            resampler = self._resamplers.get(sr)
            if resampler is None:
                resampler = AT.Resample(sr, SR).to(self.device)
                self._resamplers[sr] = resampler
            x = resampler(x)
        # zero-pad shorter clips to the training window (10 s for game, 1 s for short)
        return torch.nn.functional.pad(x, (0, max(0, self._target_samples - x.shape[-1])))

    def warmup(self, sr: int = 48000, runs: int = 2) -> None:
        """Run dummy forward passes before live streaming to pay CUDA/JIT/resampler init up front."""
        dummy = np.zeros((sr, 1), dtype=np.float32)
        for _ in range(max(1, runs)):
            self.predict(dummy, sr)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _format(self, p: np.ndarray) -> list[dict]:
        order = np.argsort(-p)
        picks = [order[0]] + [i for i in order[1:3] if p[i] > 0.5]
        scores = {c: float(v) for c, v in zip(self.classes, p)}
        return [{"class": self.classes[i], "scores": scores, "azimuth": None, "distance": None} for i in picks]

    @torch.no_grad()
    def predict_batch(self, audios, sr: int) -> list[list[dict]]:
        if not audios:
            return []
        batch = torch.cat([self._prep(a, sr) for a in audios], dim=0)
        mel = self.mel(batch).unsqueeze(1)
        k = mel.shape[0]
        if k in self._cuda_graphs and tuple(mel.shape[2:]) == self._graph_mel_shape:
            graph, static_in, static_out = self._cuda_graphs[k]
            static_in.copy_(mel.half())
            graph.replay()
            probs = static_out.cpu().numpy()
        elif self._cuda_graphs:
            _, feat = self.model(mel.half())
            probs = torch.sigmoid(self.head(feat.float())).cpu().numpy()
        else:
            # the authors trained in fp16 and recommend fp16 autocast on CUDA, fp32 on CPU
            with torch.autocast("cuda") if self.device.type == "cuda" else nullcontext():
                _, feat = self.model(mel)
            probs = torch.sigmoid(self.head(feat.float())).cpu().numpy()
        return [self._format(p) for p in probs]

    @torch.no_grad()
    def predict(self, audio, sr):
        return self.predict_batch([audio], sr)[0]


class Adapter(_BaseEfficientATAdapter):
    """Default 10 s zero-padded EfficientAT mn10 game-data classifier."""

    name = "efficientat_mn10 + game-data head"

    def __init__(self, device: str = "cuda", use_cuda_graph: bool = True):
        super().__init__(head_path=HEAD, device=device, use_cuda_graph=use_cuda_graph, pad_seconds=10.0)
