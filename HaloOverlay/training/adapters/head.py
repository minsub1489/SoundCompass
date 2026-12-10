"""Trained classification heads (train_head.py) on frozen embeddings: EfficientAT mn10 (960-d penultimate
features) or LAION CLAP larger_general (512-d audio embedding). Class only.
Returns the top class, plus up to two more classes whose probability passes 0.5 (polyphonic scenes)."""
from contextlib import nullcontext

import numpy as np
import torch

from adapters._common import CLASSES, WEIGHTS, mono_tensor, pad_to


def embedder(backbone, device):
    """backbone name -> function(audio (n, ch), sr) -> 1-D numpy embedding."""
    if backbone == "efficientat_mn10":
        from adapters.efficientat_mn10 import Adapter as Base

        base = Base(device)

        @torch.no_grad()
        def emb(audio, sr):
            x = pad_to(mono_tensor(audio, sr, 32000, base.device), 10.0, 32000)
            with torch.autocast("cuda") if base.device.type == "cuda" else nullcontext():
                _, feat = base.model(base.mel(x).unsqueeze(0))
            return feat.float()[0].cpu().numpy()
    elif backbone == "clap_general":
        from adapters.clap_general import Adapter as Base
        from adapters.clap_general import _emb

        base = Base(device)

        @torch.no_grad()
        def emb(audio, sr):
            x = mono_tensor(audio, sr, 48000, base.device)[0].cpu().numpy()
            a = base.proc(audio=x, sampling_rate=48000, return_tensors="pt", padding=base.padding).to(base.device)
            return torch.nn.functional.normalize(_emb(base.model.get_audio_features(**a)), dim=-1)[0].cpu().numpy()
    else:
        raise ValueError(backbone)
    return emb


class Adapter:
    backbone = "efficientat_mn10"
    name = "EfficientAT mn10 + trained head"

    def __init__(self, device="cuda"):
        from train_head import head_model

        self.device = torch.device(device)
        self.emb = embedder(self.backbone, device)
        ck = torch.load(WEIGHTS / "heads" / f"{getattr(self, 'weights', self.backbone)}.pt", map_location="cpu", weights_only=False)
        assert ck["classes"] == CLASSES, "head was trained on a different class list"
        self.head = head_model(ck["dim"])
        self.head.load_state_dict(ck["state"])
        self.head.to(self.device).eval()

    @torch.no_grad()
    def predict(self, audio, sr):
        e = torch.tensor(self.emb(audio, sr), device=self.device)[None]
        p = torch.sigmoid(self.head(e))[0].cpu().numpy()
        order = np.argsort(-p)
        picks = [order[0]] + [i for i in order[1:3] if p[i] > 0.5]
        scores = {c: float(v) for c, v in zip(CLASSES, p)}
        return [{"class": CLASSES[i], "scores": scores, "azimuth": None, "distance": None} for i in picks]
