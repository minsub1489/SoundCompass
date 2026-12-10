"""PSELDNets multi-ACCDOA, CNN14 encoder + Conformer decoder."""
from adapters.pseldnets import Adapter as _Base


class Adapter(_Base):
    method, backbone, model_yaml, ckpt = "multi_accdoa", "CRNN", "crnn.yaml", "mACCDOA-CNN14-Conformer-0.582.ckpt"
    name = "PSELDNets mACCDOA-CNN14-Conformer"
    x_from_w = False
