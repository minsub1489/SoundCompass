"""LAION CLAP larger_general (48 kHz) embedding + a head trained on the public scenes plus UE game sounds
(Saved/ModelEval/diagnosis/train_game_head.py). Class only: the top class, plus up to two more over 0.5.

The head (weights/clap_general_game.pt, 0.5 MB) is in the repository. The CLAP backbone (740 MB, Apache-2.0) is
downloaded once from Hugging Face on first use.
"""
from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as AF

HEAD = Path(__file__).parent / "weights" / "clap_general_game.pt"
SR = 48000
REPO = "laion/larger_clap_general"


def head_model(dim: int, n_classes: int) -> torch.nn.Sequential:
    """Same layers as Saved/ModelEval/train_head.py head_model, with the class count read from the checkpoint."""
    return torch.nn.Sequential(torch.nn.LayerNorm(dim), torch.nn.Dropout(0.2), torch.nn.Linear(dim, 256),
                               torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, n_classes))


class Adapter:
    name = "clap_general + game-data head"

    def __init__(self, device="cuda"):
        from transformers import ClapModel, ClapProcessor

        self.device = torch.device(device)
        ck = torch.load(HEAD, map_location="cpu", weights_only=True)
        self.classes = ck["classes"]
        self.head = head_model(ck["dim"], len(self.classes))
        self.head.load_state_dict(ck["state"])
        self.head.to(self.device).eval()
        self.proc = ClapProcessor.from_pretrained(REPO)
        self.model = ClapModel.from_pretrained(REPO).to(self.device).eval()

    def _embedding(self, audio, sr):
        x = torch.from_numpy(np.ascontiguousarray(np.asarray(audio, np.float32).mean(axis=1)))
        if sr != SR:
            x = AF.resample(x, sr, SR)
        a = self.proc(audio=x.numpy(), sampling_rate=SR, return_tensors="pt", padding="repeatpad").to(self.device)
        out = self.model.get_audio_features(**a)
        return torch.nn.functional.normalize(out if torch.is_tensor(out) else out.pooler_output, dim=-1)

    @torch.no_grad()
    def predict(self, audio, sr):
        p = torch.sigmoid(self.head(self._embedding(audio, sr).float()))[0].cpu().numpy()
        order = np.argsort(-p)
        picks = [order[0]] + [i for i in order[1:3] if p[i] > 0.5]
        scores = {c: float(v) for c, v in zip(self.classes, p)}
        return [{"class": self.classes[i], "scores": scores, "azimuth": None, "distance": None} for i in picks]
