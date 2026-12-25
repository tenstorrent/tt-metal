# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Decoded DeepSeek V4.1 device BFP4 values for compressed KV and index scoring."""

import ttnn


def rounded_index_rows(x: ttnn.Tensor, *, magnitude_bits: int) -> ttnn.Tensor:
    """Round tiled activations in groups of 16 along the last axis, preserving shape and dtype.

    Frozen uses nearest-even SFPU rounding for these rows, unlike the native tile packer.
    For each nonzero group, assume finite activations with E = floor(log2(max(abs(x))))
    in [-121, 106]. Below this range Frozen floors the step at 2**-123, and above it
    the FP32 rounding bias overflows. All-zero groups remain zero.
    """
    if (
        not 2 <= len(x.shape) <= 4
        or x.shape[-1] != 128
        or magnitude_bits not in (3, 7)
        or x.dtype not in (ttnn.float32, ttnn.bfloat16)
        or x.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError("Expected 128-wide index rows for BFP4 or BFP8 rounding")
    groups = ttnn.reshape(ttnn.typecast(x, ttnn.float32), (-1, 16))
    peak = ttnn.max(ttnn.abs(groups), dim=1, keepdim=True)
    exponent = ttnn.bitwise_and(ttnn.bitcast(peak, ttnn.int32), 0x7F800000)
    # The group exponent fixes one common step for its signed magnitudes.
    step = ttnn.multiply(ttnn.bitcast(exponent, ttnn.float32), 2.0 ** (1 - magnitude_bits))
    # Around 1.5 * 2**23 * step, adjacent FP32 values are exactly one step apart.
    bias = ttnn.multiply(step, 1.5 * 2**23)
    rounded = ttnn.subtract(ttnn.add(groups, bias), bias)
    limit = ttnn.multiply(step, float(2**magnitude_bits - 1))
    clipped = ttnn.maximum(ttnn.minimum(rounded, limit), ttnn.neg(limit))
    return ttnn.reshape(ttnn.typecast(clipped, ttnn.bfloat16), tuple(x.shape))
