"""LAION CLAP zero-shot (48 kHz): cosine similarity between the audio and text prompts for each class.
Prompts live in adapters/_common.PROMPTS; class = best mean-prompt similarity."""
import os

import torch

from adapters._common import CLASSES, PROMPTS, WEIGHTS, mono_tensor

os.environ.setdefault("HF_HOME", str(WEIGHTS.parents[1] / "hf-cache"))


def _emb(out):
    """transformers 5.x returns a model output object from get_*_features, 4.x returned the tensor."""
    return out if torch.is_tensor(out) else out.pooler_output


class Adapter:
    repo = "laion/larger_clap_general"
    name = "CLAP larger_general (zero-shot)"
    padding = "repeatpad"  # processor default; beat zero "pad" on validation scenes (0.242 vs 0.210)

    def __init__(self, device="cuda"):
        from transformers import ClapModel, ClapProcessor

        self.device = torch.device(device)
        self.proc = ClapProcessor.from_pretrained(self.repo)
        self.model = ClapModel.from_pretrained(self.repo).to(self.device).eval()
        with torch.no_grad():
            emb = []
            for c in CLASSES:
                t = self.proc(text=[f"the sound of {p}" for p in PROMPTS[c]], return_tensors="pt", padding=True).to(self.device)
                e = torch.nn.functional.normalize(_emb(self.model.get_text_features(**t)), dim=-1).mean(0)
                emb.append(torch.nn.functional.normalize(e, dim=0))
        self.text = torch.stack(emb)  # (classes, dim), computed once

    @torch.no_grad()
    def predict(self, audio, sr):
        x = mono_tensor(audio, sr, 48000, self.device)[0].cpu().numpy()
        a = self.proc(audio=x, sampling_rate=48000, return_tensors="pt", padding=self.padding).to(self.device)
        e = torch.nn.functional.normalize(_emb(self.model.get_audio_features(**a)), dim=-1)[0]
        sims = self.text @ e
        probs = torch.softmax(sims * 100.0, dim=0).cpu().numpy()  # CLIP-style logit scale
        return {"class": CLASSES[int(torch.argmax(sims))], "scores": {c: float(v) for c, v in zip(CLASSES, probs)},
                "azimuth": None, "distance": None}
