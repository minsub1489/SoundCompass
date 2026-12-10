"""Short-window (1 s) EfficientAT mn10 embedding + game-data MLP head.

Trained on 1.0 s audio crops without 10 s zero-padding (HaloOverlay/training/diagnosis/train_phase3_short_efficientat.py).
Exposes the same predict / predict_batch / CUDA Graph FP16 interface as head_efficientat_mn10_game.
"""
from pathlib import Path

from .head_efficientat_mn10_game import _BaseEfficientATAdapter

HEAD = Path(__file__).parent / "weights" / "efficientat_mn10_short.pt"


class Adapter(_BaseEfficientATAdapter):
    """1 s crop EfficientAT mn10 game-data classifier (no 10 s zero-padding)."""

    name = "efficientat_mn10_short + game-data head"

    def __init__(self, device: str = "cuda", use_cuda_graph: bool = True):
        super().__init__(head_path=HEAD, device=device, use_cuda_graph=use_cuda_graph, pad_seconds=None)
