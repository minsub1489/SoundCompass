"""EfficientAT mn10 (AudioSet) embedding + a head trained on the public scenes plus UE game sounds
(Saved/ModelEval/diagnosis/train_game_head.py). Class only: the top class, plus up to two more over 0.5.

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


class Adapter:
    name = "efficientat_mn10 + game-data head"

    def __init__(self, device="cuda"):
        self.device = torch.device(device)
        self.model = get_model(width_mult=1.0, pretrained_name="mn10_as").to(self.device).eval()
        self.mel = AugmentMelSTFT(n_mels=128, sr=SR, win_length=800, hopsize=320).to(self.device).eval()
        ck = torch.load(HEAD, map_location="cpu", weights_only=True)
        self.classes = ck["classes"]
        # same layers as Saved/ModelEval/train_head.py head_model
        self.head = torch.nn.Sequential(torch.nn.LayerNorm(ck["dim"]), torch.nn.Dropout(0.2), torch.nn.Linear(ck["dim"], 256),
                                        torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, len(self.classes)))
        self.head.load_state_dict(ck["state"])
        self.head.to(self.device).eval()
        self._resamplers: dict[int, AT.Resample] = {}

    def _resample(self, x: torch.Tensor, sr: int) -> torch.Tensor:
        if sr == SR:
            return x
        resampler = self._resamplers.get(sr)
        if resampler is None:
            resampler = AT.Resample(sr, SR).to(self.device)
            self._resamplers[sr] = resampler
        return resampler(x)

    def warmup(self, sr: int = 48000, runs: int = 2) -> None:
        """Run dummy forward passes before live streaming to pay CUDA/JIT/resampler init up front."""
        dummy = np.zeros((sr, 1), dtype=np.float32)
        for _ in range(max(1, runs)):
            self.predict(dummy, sr)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def predict(self, audio, sr):
        x = torch.from_numpy(np.ascontiguousarray(np.asarray(audio, np.float32).mean(axis=1)))[None].to(self.device)
        x = self._resample(x, sr)
        # zero-pad to 10 s like the AudioSet training clips; on 1 s inputs mn10 outputs ~1.0 for every label
        x = torch.nn.functional.pad(x, (0, max(0, 10 * SR - x.shape[-1])))
        # the authors trained in fp16 and recommend fp16 autocast on CUDA, fp32 on CPU
        with torch.autocast("cuda") if self.device.type == "cuda" else nullcontext():
            _, feat = self.model(self.mel(x).unsqueeze(0))
        p = torch.sigmoid(self.head(feat.float()))[0].cpu().numpy()
        order = np.argsort(-p)
        picks = [order[0]] + [i for i in order[1:3] if p[i] > 0.5]
        scores = {c: float(v) for c, v in zip(self.classes, p)}
        return [{"class": self.classes[i], "scores": scores, "azimuth": None, "distance": None} for i in picks]
