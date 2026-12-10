"""PSELDNets EINV2 (separate SED and DOA branches, 3 tracks, permutation-invariant training), HTSAT."""
from adapters.pseldnets import Adapter as _Base


class Adapter(_Base):
    method, backbone, model_yaml, ckpt = "einv2", "HTSAT", "htsat.yaml", "EINV2-HTSAT-0.597.ckpt"
    name = "PSELDNets EINV2-HTSAT"
