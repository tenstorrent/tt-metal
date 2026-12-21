# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 checkpoint weight formats. CPU inputs, FP32 results."""

import torch


def _check_scale(scale: torch.Tensor, shape: tuple[int, int]) -> None:
    if scale.dtype != torch.float8_e8m0fnu or scale.shape != shape:
        raise ValueError(f"Expected E8M0 scales of shape {shape}, got {scale.dtype} {tuple(scale.shape)}")


def dequant_fp8(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dense E4M3 matrix with one E8M0 scale per 32 x 32 block, including partial edges."""
    if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn:
        raise ValueError("Expected an E4M3 weight matrix")
    rows, cols = weight.shape
    _check_scale(scale, ((rows + 31) // 32, (cols + 31) // 32))
    factors = scale.float().repeat_interleave(32, 0).repeat_interleave(32, 1)
    return weight.float() * factors[:rows, :cols]


def dequant_fp4(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Routed expert E2M1 matrix, even columns in low nibbles, E8M0 per 32 columns."""
    if weight.ndim != 2 or weight.dtype != torch.int8 or weight.size(1) % 16:
        raise ValueError("Expected a packed int8 matrix with 16 bytes per group")
    rows, cols = weight.shape
    _check_scale(scale, (rows, cols // 16))
    magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    values = torch.cat((magnitudes, -magnitudes))
    codes = torch.arange(256)
    pairs = torch.stack((values[codes & 15], values[codes >> 4]), dim=1)
    groups = pairs[weight.view(torch.uint8).int()].reshape(rows, cols // 16, 32)
    return (groups * scale.float().unsqueeze(-1)).flatten(1)
