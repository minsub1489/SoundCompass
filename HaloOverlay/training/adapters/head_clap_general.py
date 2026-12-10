"""CLAP larger_general embedding + head trained on the rendered game scenes (train_head.py)."""
from adapters.head import Adapter as _Base


class Adapter(_Base):
    backbone = "clap_general"
    name = "CLAP larger_general + trained head"
