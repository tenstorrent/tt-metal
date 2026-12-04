"""Helpers for the DSv4.1 Flash routed-expert precision study (jerrywang, local).

Device layout facts this mirrors (tt-blaze hot_cold_expert_meta / transforms.bspm / tile_utils):
- Each routed projection is packed in logical (K, N) = checkpoint W[out, in] transposed; gate/up get the FFN RMSNorm
  gamma folded into their K rows (GammaMode.FOLD), down does not.
- BFP shares one exponent per face row: 16 consecutive N (output) values at one K (input) index.
- Tile precision maps (BSPM) list, per expert and projection (0 gate/w1, 1 up/w3, 2 down/w2), one BitSculpt code per
  32x32 tile, flat index = out_tile * in_tiles + in_tile. BitSculpt codes: 0 zero, 1 bfp2, 2 bfp4, 3 bfp8 (bfp8 is
  refused for DRAM experts).
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch

CKPT = Path(__import__("os").environ.get("JW_CKPT", "/mnt/nvme0/jerrywang/weights/DeepSeek-V4.1-Flash"))
PROJ = ("w1", "w3", "w2")  # BSPM proj index order: gate, up, down
PROJ_NAME = {"w1": "gate_proj", "w3": "up_proj", "w2": "down_proj"}
FP4_VALUES = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
BS_ZERO, BS_BFP2, BS_BFP4, BS_BFP8 = 0, 1, 2, 3
MANT = {"bfp4": 3, "bfp2": 1}

_weight_map = None


def weight_map():
    global _weight_map
    if _weight_map is None:
        _weight_map = json.load(open(CKPT / "model.safetensors.index.json"))["weight_map"]
    return _weight_map


def _get(key):
    from safetensors import safe_open

    with safe_open(str(CKPT / weight_map()[key]), framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def dequant_fp4(w_i8: torch.Tensor, scale_e8m0: torch.Tensor) -> torch.Tensor:
    """MXFP4 [out, in/2] packed (low nibble first) + E8M0 [out, in/32] -> float32 [out, in]."""
    u = w_i8.view(torch.uint8)
    lo, hi = (u & 0xF).long(), (u >> 4).long()
    vals = torch.stack([FP4_VALUES[lo], FP4_VALUES[hi]], dim=-1).reshape(u.shape[0], -1)
    s = torch.pow(2.0, scale_e8m0.view(torch.uint8).float() - 127.0)
    return vals * s.repeat_interleave(32, dim=1)


def expert_weight(layer: int, expert: int, proj: str) -> torch.Tensor:
    p = f"layers.{layer}.ffn.experts.{expert}.{proj}"
    return dequant_fp4(_get(f"{p}.weight"), _get(f"{p}.scale"))


def ffn_gamma(layer: int) -> torch.Tensor:
    return _get(f"layers.{layer}.ffn_norm.weight").float()


def bfp_qdq(x: torch.Tensor, mant_bits: int, group_dim: int = -1) -> torch.Tensor:
    """BFP quantize-dequantize matching tt-blaze tile_utils (RNE, shared exponent = max exponent of each group of 16
    consecutive values along ``group_dim``). x float32, size along group_dim divisible by 16."""
    if group_dim not in (-1, x.ndim - 1):
        return bfp_qdq(x.transpose(group_dim, -1).contiguous(), mant_bits).transpose(group_dim, -1)
    shp = x.shape
    g = x.reshape(-1, 16).contiguous()
    u = g.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    exp = (u >> 23) & 0xFF
    sexp = exp.max(dim=-1, keepdim=True).values
    man = ((u & 0x7FFFFF) | (1 << 23)) >> torch.clamp(sexp - exp, max=40)
    shift = 24 - mant_bits
    rv = man & ((1 << shift) - 1)
    m = man >> shift
    tie = 1 << (shift - 1)
    up = (rv > tie) | ((rv == tie) & ((m & 1) == 1))
    m = torch.clamp(m + up.long(), max=(1 << mant_bits) - 1)
    m = torch.where(exp == 0, torch.zeros_like(m), m)
    sign = torch.where(g < 0, -1.0, 1.0)
    # value = m * 2^(sexp - 127 - (mant_bits - 1))
    val = m.float() * torch.pow(2.0, (sexp - 127 - (mant_bits - 1)).float())
    return (sign * val).reshape(shp)


def device_logical(w_out_in: torch.Tensor, proj: str, gamma: torch.Tensor | None) -> torch.Tensor:
    """The (K, N) matrix the device packs: W^T, with gamma folded into K rows for gate/up."""
    wl = w_out_in.t().contiguous()
    if proj in ("w1", "w3") and gamma is not None:
        wl = wl * gamma[:, None]
    return wl


def tile_codes_from_logical(codes_kn: np.ndarray) -> np.ndarray:
    """(K_tiles, N_tiles) codes in logical orientation -> flat BSPM order (out_tile * in_tiles + in_tile)."""
    return np.ascontiguousarray(codes_kn.T).reshape(-1)


_BSPM_STRUCT = struct.Struct("<4sIIIIIIIIB3xII")


def write_bspm(path: Path, layer: int, codes: np.ndarray, tile_rows: int = 0, tile_cols: int = 0) -> float:
    """codes: uint8 (n_experts, 3, tiles_per_proj) BitSculpt codes. Returns mean bits/weight (bfp2 2.5, bfp4 4.5)."""
    codes = np.ascontiguousarray(codes.astype(np.uint8))
    n_e, n_p, tpp = codes.shape
    bytes_per_tile = np.array([0, 320, 576, 1088])[codes]
    bits = float(bytes_per_tile.mean() * 8 / 1024)
    hdr = _BSPM_STRUCT.pack(b"BSPM", 1, layer, n_e, n_p, tpp, tile_rows, tile_cols, 32, 1, 3500, int(bits * 1000))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(hdr + b"\0" * (64 - len(hdr)))
        f.write(codes.tobytes())
    return bits


def bspm_path(root: Path, layer: int) -> Path:
    return Path(root) / f"layer_{layer}" / "precision_map_B_3.5.bspm"


def bfp_qdq_fast(x: torch.Tensor, mant_bits: int) -> torch.Tensor:
    """Float-math BFP quantize-dequantize along the last axis in groups of 16 (RNE, max-exponent sharing).
    Matches bfp_qdq except where the hardware's bit truncation during exponent alignment turns a near-tie into a
    tie (rare); use bfp_qdq for anything that must be bit-exact on device."""
    shp = x.shape
    g = x.reshape(-1, 16)
    amax = g.abs().amax(dim=-1, keepdim=True)
    _, e = torch.frexp(amax)  # amax = m * 2^e, m in [0.5, 1): floor(log2 amax) = e - 1
    step = torch.ldexp(torch.ones_like(amax), e - 1 - (mant_bits - 1))
    lim = float((1 << mant_bits) - 1)
    q = torch.clamp(torch.round(g / step), -lim, lim) * step
    q = torch.where(amax > 0, q, torch.zeros_like(q))
    return q.reshape(shp)


def device_qdq(w_out_in: torch.Tensor, proj: str, gamma: torch.Tensor, mant_bits: int, *, split: bool = False,
               exact: bool = False) -> torch.Tensor:
    """What the device holds for one routed projection, mapped back to checkpoint [out, in] (gamma unfolded).
    split: bfp4 + bfp2 residual (two streams). exact: bit-exact quantizer (slow)."""
    qf = bfp_qdq if exact else (lambda t, m: bfp_qdq_fast(t, m))
    wl = device_logical(w_out_in, proj, gamma)
    q = qf(wl, mant_bits)
    if split:
        q = q + qf(wl - q, 1)
    if proj in ("w1", "w3"):
        q = q / gamma[:, None]
    return q.t().contiguous()
