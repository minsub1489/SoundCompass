"""EfficientAT MobileNetV3 (AudioSet), class only. https://github.com/fschmid56/EfficientAT"""
import os
from contextlib import nullcontext

import torch

from adapters._common import REPOS, WEIGHTS, audioset_index, in_repo, mono_tensor, pad_to, class_scores, pick_class


class Adapter:
    model_name = "mn10_as"
    name = "EfficientAT mn10_as"

    def __init__(self, device="cuda"):
        os.environ.setdefault("TORCH_HOME", str(WEIGHTS / "torch"))
        with in_repo(REPOS / "EfficientAT"):
            from helpers.utils import NAME_TO_WIDTH, labels
            from models.mn.model import get_model
            from models.preprocess import AugmentMelSTFT

            self.device = torch.device(device)
            self.model = get_model(width_mult=NAME_TO_WIDTH(self.model_name), pretrained_name=self.model_name).to(self.device).eval()
        self.mel = AugmentMelSTFT(n_mels=128, sr=32000, win_length=800, hopsize=320).to(self.device).eval()
        self.index = audioset_index(list(labels))

    @torch.no_grad()
    def predict(self, audio, sr):
        x = pad_to(mono_tensor(audio, sr, 32000, self.device), 10.0, 32000)
        # the authors trained in fp16 and recommend fp16 autocast on CUDA, fp32 on CPU
        with torch.autocast("cuda") if self.device.type == "cuda" else nullcontext():
            logits, _ = self.model(self.mel(x).unsqueeze(0))
        probs = torch.sigmoid(logits.float())[0].cpu().numpy()
        return {"class": pick_class(probs, self.index), "scores": class_scores(probs, self.index), "azimuth": None, "distance": None}
