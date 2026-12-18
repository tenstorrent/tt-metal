"""Host-side bfp8_b / bfp4_b tile packing, bit-exact with tt-metal's packer (tt_metal/impl/data_format/bfp_simd.hpp
`row_scalar`): shared exponent = max fp32 exponent of each 16-value face row, significands aligned, round half to even,
saturate, signed zero suppressed. No ttnn import: usable in the weight converter without opening the devices.

Tile byte layout (32x32, faces 16x16 in order TL, TR, BL, BR): 64 exponent bytes (one per face row, face-major),
then the mantissa bytes, face-major, row-major in the face: bfp8 one byte per element (sign<<7 | 7-bit magnitude),
bfp4 one nibble per element (sign<<3 | 3-bit magnitude), element 2i in the low nibble.
"""
from __future__ import annotations

import torch

TILE = 32
BITS = {"bfp8": 7, "bfp4": 3}
TILE_BYTES = {"bfp8": 64 + 1024, "bfp4": 64 + 512}


def _rows(x: torch.Tensor) -> torch.Tensor:
    """[T, 32, 32] -> [T, 64, 16] face rows in packing order."""
    t = x.shape[0]
    return x.reshape(t, 2, 16, 2, 16).permute(0, 1, 3, 2, 4).reshape(t, 64, 16)


def pack_tiles(x: torch.Tensor, fmt: str = "bfp8") -> torch.Tensor:
    """x: [T, 32, 32] float32 tiles (row-major within the tile) -> uint8 [T, TILE_BYTES[fmt]]."""
    bits = BITS[fmt]
    x = x.contiguous().float()
    t = x.shape[0]
    w = _rows(x).contiguous().view(torch.int32)
    exp = (w >> 23) & 255
    shared = exp.amax(dim=-1, keepdim=True)
    mant = (w & 0x7FFFFF) | 0x800000
    diff = shared - exp
    mant = torch.where(diff >= 32, torch.zeros_like(mant), mant >> diff.clamp(max=31))
    shift = 24 - bits
    mant = (mant + ((1 << (shift - 1)) - 1) + ((mant >> shift) & 1)) >> shift
    mant = torch.where(exp != 0, mant.clamp(max=(1 << bits) - 1), torch.zeros_like(mant))
    sign = (w >> 31) & 1
    code = torch.where(mant != 0, mant | (sign << bits), torch.zeros_like(mant)).to(torch.uint8)
    if bits == 3:
        code = code[..., 0::2] | (code[..., 1::2] << 4)
    out = torch.empty(t, TILE_BYTES[fmt], dtype=torch.uint8)
    out[:, :64] = shared.squeeze(-1).to(torch.uint8)
    out[:, 64:] = code.reshape(t, -1)
    return out


def unpack_tiles(b: torch.Tensor, fmt: str = "bfp8") -> torch.Tensor:
    """Inverse of pack_tiles: uint8 [T, TILE_BYTES] -> float32 [T, 32, 32] (exact decode of the stored values)."""
    bits = BITS[fmt]
    t = b.shape[0]
    shared = b[:, :64].long()  # [T, 64]
    m = b[:, 64:].long().reshape(t, 64, -1)
    if bits == 3:
        m = torch.stack([m & 15, m >> 4], dim=-1).reshape(t, 64, 16)
    sign = (m >> bits) & 1
    mag = m & ((1 << bits) - 1)
    # value = mag / 2^(bits-1) * 2^(shared-127)
    val = mag.double() * torch.pow(2.0, (shared - 127 - (bits - 1)).double()).unsqueeze(-1)
    val = torch.where(sign == 1, -val, val).float()
    return val.reshape(t, 2, 2, 16, 16).permute(0, 1, 3, 2, 4).reshape(t, 32, 32)


def tilize(m: torch.Tensor) -> torch.Tensor:
    """[R, C] (multiples of 32) -> [R/32, C/32, 32, 32]."""
    r, c = m.shape
    return m.reshape(r // TILE, TILE, c // TILE, TILE).permute(0, 2, 1, 3)
