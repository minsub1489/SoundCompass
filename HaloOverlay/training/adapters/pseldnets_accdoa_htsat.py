"""PSELDNets single-track ACCDOA, HTSAT (for comparison with the multi-track variants)."""
from adapters.pseldnets import Adapter as _Base


class Adapter(_Base):
    method, backbone, model_yaml, ckpt = "accdoa", "HTSAT", "htsat.yaml", "ACCDOA-HTSAT-0.566.ckpt"
    name = "PSELDNets ACCDOA-HTSAT"
