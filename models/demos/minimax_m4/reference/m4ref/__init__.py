"""Shared MiniMax-M4 torch reference (prefill + decode agents). Torch only; see README.md."""
from .config import M4Config
from .weights import SyntheticM4Weights
from .model import M4Reference, LayerOut, device_order, e4m3_truncate, rotary_permutation
