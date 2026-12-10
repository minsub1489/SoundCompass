"""EfficientAT mn40_as_ext, the largest/best EfficientAT checkpoint (AudioSet mAP .487), class only."""
from adapters.efficientat_mn10 import Adapter as _Base


class Adapter(_Base):
    model_name = "mn40_as_ext"
    name = "EfficientAT mn40_as_ext"
