# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Torch oracle for 512-channel Flash history records, independent of the device bit packing."""

import torch


def encode_rows(x: torch.Tensor) -> torch.Tensor:
    """Round to nearest even, saturate each signed magnitude and duplicate the 32 biased exponents."""
    assert x.shape[-1] == 512 and x.dtype == torch.bfloat16
    groups = x.float().unflatten(-1, (32, 16))
    peak = groups.abs().amax(dim=-1)
    exponent = torch.frexp(peak).exponent + 126
    exponent = torch.where(peak == 0, 0, exponent)
    # Double keeps the zero group's scale representable even when FP32 subnormals are flushed.
    step = torch.exp2((exponent - 129).double()).unsqueeze(-1)
    values = torch.round(groups.double() / step).clamp(-7, 7).to(torch.int32).flatten(-2)
    codes = values.abs() | ((values < 0).int() << 3)
    packed = codes[..., ::2] | (codes[..., 1::2] << 4)
    return torch.cat((exponent, exponent, packed), dim=-1).to(torch.uint8)


def decode_rows(rows: torch.Tensor) -> torch.Tensor:
    """Decode low nibble first, checking the aligned second copy of the exponents."""
    assert rows.shape[-1] == 320 and rows.dtype == torch.uint8
    exponent, duplicate, payload = rows.split((32, 32, 256), dim=-1)
    assert torch.equal(exponent, duplicate)
    codes = torch.stack((payload & 15, payload >> 4), dim=-1).flatten(-2)
    magnitudes = (codes & 7).float()
    values = torch.where(codes < 8, magnitudes, -magnitudes)
    step = torch.exp2(exponent.double() - 129).repeat_interleave(16, dim=-1)
    return (values * step).bfloat16()
