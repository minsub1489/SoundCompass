"""EfficientAT mn10 + the game-data head retrained with Lvl_FootstepTest clips (A/B against the old built-in head)."""
from adapters.head import Adapter as _Base


class Adapter(_Base):
    backbone = "efficientat_mn10"
    weights = "efficientat_mn10_game_footstep"
    name = "efficientat_mn10 + game-data head (footstep retrain)"

