"""Strata: 3D CT and MR encoders and vision-language models (Damron, MS thesis, 2026)."""
from .models import CTMAE, MRMAE, StrataCT, StrataModel, StrataMR, TokenGrid
from .preprocessing import Volume, from_array, load_nifti

__version__ = "0.1.0"

from_pretrained = StrataModel.from_pretrained

__all__ = ["CTMAE", "MRMAE", "StrataCT", "StrataMR", "StrataModel", "TokenGrid", "Volume",
           "from_array", "from_pretrained", "load_nifti"]
