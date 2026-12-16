# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek V4.1 logical checkpoint and activation formats. CPU inputs, FP32 results."""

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


def _groups(x: torch.Tensor, size: int) -> torch.Tensor:
    if x.ndim == 0 or x.size(-1) % size:
        raise ValueError(f"Expected a last dimension divisible by {size}")
    return x.float().unflatten(-1, (x.size(-1) // size, size))


def _e8m0_scale(amax: torch.Tensor, maximum: float) -> torch.Tensor:
    # The kernel multiplies by the FP32 reciprocal before rounding up. log2
    # can round a value just above a power of two back onto that boundary.
    fraction, exponent = torch.frexp(amax * (1.0 / maximum))
    return torch.ldexp(torch.ones_like(amax), exponent - (fraction == 0.5).int())


def _e4m3(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(-448, 448).to(torch.float8_e4m3fn).float()


def fp8_round_trip(x: torch.Tensor) -> torch.Tensor:
    """Linear inputs and window KV, E4M3 with E8M0 per 32 values."""
    groups = _groups(x, 32)
    scale = _e8m0_scale(groups.abs().amax(-1, keepdim=True).clamp_min(1e-4), 448)
    return (_e4m3(groups / scale) * scale).flatten(-2)


def _fp4_round_trip(groups: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    x = (groups / scale).clamp(-6, 6)
    # E2M1 spacing is 1/2 below 2, 1 below 4, and 2 thereafter.
    # Within each range round-to-even chooses the even mantissa at ties.
    step = torch.where(x.abs() < 2, 0.5, torch.where(x.abs() < 4, 1.0, 2.0))
    return (torch.round(x / step) * step * scale).flatten(-2)


def index_fp4_round_trip(x: torch.Tensor) -> torch.Tensor:
    """Index keys and queries, E2M1 with E8M0 per 32 values."""
    groups = _groups(x, 32)
    scale = _e8m0_scale(groups.abs().amax(-1, keepdim=True).clamp_min(6 * 2.0**-126), 6)
    return _fp4_round_trip(groups, scale)


def kv_fp4_round_trip(x: torch.Tensor) -> torch.Tensor:
    """Compressed KV, E2M1 with E4M3 per 16 values."""
    groups = _groups(x, 16)
    scale = _e4m3(groups.abs().amax(-1, keepdim=True).clamp_min(6 * 2.0**-9) / 6)
    return _fp4_round_trip(groups, scale)
