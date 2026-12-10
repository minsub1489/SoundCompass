"""PSELDNets EINV2-HTSAT trained with the AGG loss (AGG_LOSS.md in the repo)."""
from adapters.pseldnets import Adapter as _Base


class Adapter(_Base):
    method, backbone, model_yaml, ckpt = "einv2", "HTSAT", "htsat.yaml", "EINV2-HTSAT-AGG1-0.514.ckpt"
    name = "PSELDNets EINV2-HTSAT-AGG1"
