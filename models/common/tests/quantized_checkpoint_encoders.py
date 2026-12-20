# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reference MXFP8 / NVFP4 encoders written from the format specs, for the tests of
``models/common/quantized_checkpoint.py`` and of the loaders that read quantized checkpoints with it."""

import torch

from models.common.quantized_checkpoint import E2M1_VALUES

FP8_MAX = 448.0
FP4_MAX = 6.0


def quantize_mxfp8(w: torch.Tensor, block: int = 32):
    """Per 32-element block along K: UE8M0 scale 2^e with e = ceil(log2(amax / 448)), fp8 = w / 2^e."""
    n, k = w.shape
    blocks = w.float().view(n, k // block, block)
    amax = blocks.abs().amax(-1, keepdim=True).clamp(min=2.0**-100)
    e = torch.ceil(torch.log2(amax / FP8_MAX))
    fp8 = (blocks / torch.exp2(e)).to(torch.float8_e4m3fn).view(n, k)
    return fp8, (e.squeeze(-1) + 127).to(torch.uint8)


def round_to_e2m1_codes(x: torch.Tensor) -> torch.Tensor:
    """Nearest E2M1 code (sign in bit 3) for each value of ``x`` (already in [-6, 6])."""
    mags = torch.tensor(E2M1_VALUES[:8])
    idx = (x.abs().unsqueeze(-1) - mags).abs().argmin(-1)
    return idx | ((x < 0).to(torch.long) << 3)


def pack_low_nibble_first(codes: torch.Tensor) -> torch.Tensor:
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)


def quantize_nvfp4(w: torch.Tensor, group: int = 16):
    """compressed-tensors NVFP4: global = 448*6/amax, per-16 fp8 scale = group_amax/6 * global,
    codes = e2m1(w * global / scale), two codes per byte (element 2j low nibble)."""
    n, k = w.shape
    w = w.float()
    global_scale = torch.tensor(FP8_MAX * FP4_MAX / w.abs().max().item(), dtype=torch.float32)
    groups = w.view(n, k // group, group)
    scale = (groups.abs().amax(-1) / FP4_MAX * global_scale).to(torch.float8_e4m3fn)
    scaled = groups * global_scale / scale.float().clamp(min=2.0**-9).unsqueeze(-1)
    codes = round_to_e2m1_codes(scaled.clamp(-FP4_MAX, FP4_MAX)).view(n, k)
    return pack_low_nibble_first(codes), scale, global_scale
