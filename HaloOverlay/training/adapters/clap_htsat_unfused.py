"""LAION CLAP htsat-unfused (the original 630k-audioset release) zero-shot, same prompts as clap_general."""
from adapters.clap_general import Adapter as _Base


class Adapter(_Base):
    repo = "laion/clap-htsat-unfused"
    name = "CLAP htsat-unfused (zero-shot)"
