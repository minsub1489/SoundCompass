"""PSELDNets multi-ACCDOA, PaSST backbone."""
from adapters.pseldnets import Adapter as _Base


class Adapter(_Base):
    method, backbone, model_yaml, ckpt = "multi_accdoa", "PASST", "passt.yaml", "mACCDOA-PaSST-0.562.ckpt"
    name = "PSELDNets mACCDOA-PaSST"
    x_from_w = False
