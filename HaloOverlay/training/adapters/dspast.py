"""DSpAST stage 3 (Spatial-AST successor with GCC/ILD features and separate class/azimuth/elevation/distance
tokens), same inputs and outputs as spatial_ast. https://github.com/wilkinghoff/DSpAST"""
from adapters.spatial_ast import Adapter as _Base
from adapters._common import WEIGHTS


class Adapter(_Base):
    repo_dir = "DSpAST"
    module = "dspast"
    ckpt = WEIGHTS / "dspast/DSpAST-stage3"
    name = "DSpAST stage3"
