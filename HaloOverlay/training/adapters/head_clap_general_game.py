"""clap_general embedding + head trained on the public scenes plus UE game clips (diagnosis/train_game_head.py)."""
from adapters.head import Adapter as _Base


class Adapter(_Base):
    backbone = "clap_general"
    weights = "clap_general_game"
    name = "clap_general + game-data head"
