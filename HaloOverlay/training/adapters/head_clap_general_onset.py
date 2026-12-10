"""CLAP larger_general embedding + head trained on onset-aligned clips of 0.15-1.0 s (diagnosis/train_onset_head.py)."""
from adapters.head import Adapter as _Base


class Adapter(_Base):
    backbone = "clap_general"
    weights = "clap_general_onset"
    name = "CLAP larger_general + onset-aligned head"
