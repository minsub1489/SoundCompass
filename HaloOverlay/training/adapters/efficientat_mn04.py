"""EfficientAT mn04_as, the smallest useful EfficientAT checkpoint (0.98M params), class only."""
from adapters.efficientat_mn10 import Adapter as _Base


class Adapter(_Base):
    model_name = "mn04_as"
    name = "EfficientAT mn04_as"
