"""LAION CLAP larger_general (48 kHz) embedding + a head trained on the public scenes plus UE game sounds
(HaloOverlay/training/diagnosis/train_game_head.py). Class only: the top class, plus up to two more over 0.5.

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
    """Same layers as HaloOverlay/training/train_head.py head_model, with the class count read from the checkpoint."""
    return torch.nn.Sequential(torch.nn.LayerNorm(dim), torch.nn.Dropout(0.2), torch.nn.Linear(dim, 256),
                               torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, n_classes))


def _load_clap(ClapModel, ClapProcessor):
    local_hub = Path(__file__).resolve().parents[4] / "HaloOverlay" / "training" / "hf-cache" / "hub"
    if (local_hub / "models--laion--larger_clap_general").exists():
        try:
            return (
                ClapProcessor.from_pretrained(REPO, local_files_only=True),
                ClapModel.from_pretrained(REPO, local_files_only=True),
            )
        except Exception:
            return (
                ClapProcessor.from_pretrained(REPO, cache_dir=str(local_hub), local_files_only=True),
                ClapModel.from_pretrained(REPO, cache_dir=str(local_hub), local_files_only=True),
            )
    return ClapProcessor.from_pretrained(REPO), ClapModel.from_pretrained(REPO)


class Adapter:
    name = "clap_general + game-data head"

    def __init__(self, device="cuda"):
        from transformers import ClapModel, ClapProcessor

        self.device = torch.device(device)
        ck = torch.load(HEAD, map_location="cpu", weights_only=True)
        self.classes = ck["classes"]
        self.head = head_model(ck["dim"], len(self.classes))
        self.head.load_state_dict(ck["state"])
        self.head.to(self.device).eval().requires_grad_(False)
        self.proc, self.model = _load_clap(ClapModel, ClapProcessor)
        self.model = self.model.to(self.device).eval().requires_grad_(False)

    def _prep_mono(self, audio, sr: int) -> np.ndarray:
        arr = np.asarray(audio, np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        elif arr.ndim != 1:
            raise ValueError(f"expected 1D or 2D audio, got shape {arr.shape}")
        x = torch.from_numpy(np.ascontiguousarray(arr))
        if sr != SR:
            x = AF.resample(x, sr, SR)
        return x.numpy()

    def _embedding_batch(self, audios, sr: int) -> torch.Tensor:
        xs = [self._prep_mono(a, sr) for a in audios]
        a = self.proc(audio=xs, sampling_rate=SR, return_tensors="pt", padding="repeatpad").to(self.device)
        out = self.model.get_audio_features(**a)
        return torch.nn.functional.normalize(out if torch.is_tensor(out) else out.pooler_output, dim=-1)

    def _format(self, p: np.ndarray) -> list[dict]:
        order = np.argsort(-p)
        picks = [order[0]] + [i for i in order[1:3] if p[i] > 0.5]
        scores = {c: float(v) for c, v in zip(self.classes, p)}
        return [{"class": self.classes[i], "scores": scores, "azimuth": None, "distance": None} for i in picks]

    @torch.no_grad()
    def predict_batch(self, audios, sr: int) -> list[list[dict]]:
        if not audios:
            return []
        probs = torch.sigmoid(self.head(self._embedding_batch(audios, sr).float())).cpu().numpy()
        return [self._format(p) for p in probs]

    @torch.no_grad()
    def predict(self, audio, sr):
        return self.predict_batch([audio], sr)[0]
