"""efficientat_mn10 embedding + head trained on the public scenes plus UE game clips (diagnosis/train_game_head.py)."""
from adapters.head import Adapter as _Base


class Adapter(_Base):
    backbone = "efficientat_mn10"
    weights = "efficientat_mn10_game"
    name = "efficientat_mn10 + game-data head"
