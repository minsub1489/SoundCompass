"""PANNs MobileNetV1 (AudioSet mAP .389), the small PANNs model, class only."""
from adapters.panns_cnn14 import Adapter as _Base


class Adapter(_Base):
    arch = "MobileNetV1"
    ckpt = "MobileNetV1_mAP=0.389.pth"
    name = "PANNs MobileNetV1"
    pad_s = 10.0  # 10 s zero padding won on validation scenes (0.199 vs 0.193)
