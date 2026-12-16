# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Decoded DeepSeek V4.1 device BFP4 values for compressed KV and index scoring."""

import ttnn


def bfp4_round_trip(x: ttnn.Tensor) -> ttnn.Tensor:
    """Round tiled BF16 activations in groups of 16 along the last axis, preserving shape and dtype.

    Frozen uses nearest-even SFPU rounding for these rows, unlike the native tile packer.
    For each nonzero group, assume finite activations with E = floor(log2(max(abs(x))))
    in [-121, 106]. Below this range Frozen floors the step at 2**-123, and above it
    the FP32 rounding bias overflows. All-zero groups remain zero.
    """
    if (
        not 2 <= len(x.shape) <= 4
        or x.shape[-1] not in (128, 512)
        or x.dtype != ttnn.bfloat16
        or x.layout != ttnn.TILE_LAYOUT
    ):
        raise ValueError("Expected tiled BF16 index or compressed KV rows of width 128 or 512")
    groups = ttnn.reshape(ttnn.typecast(x, ttnn.float32), (-1, 16))
    peak = ttnn.max(ttnn.abs(groups), dim=1, keepdim=True)
    exponent = ttnn.bitwise_and(ttnn.bitcast(peak, ttnn.int32), 0x7F800000)
    # For exponent E, the three magnitude bits represent multiples of 2**(E-2).
    step = ttnn.multiply(ttnn.bitcast(exponent, ttnn.float32), 0.25)
    # Around 1.5 * 2**23 * step, adjacent FP32 values are exactly one step apart.
    bias = ttnn.multiply(step, 1.5 * 2**23)
    rounded = ttnn.subtract(ttnn.add(groups, bias), bias)
    limit = ttnn.multiply(step, 7.0)
    clipped = ttnn.maximum(ttnn.minimum(rounded, limit), ttnn.neg(limit))
    return ttnn.reshape(ttnn.typecast(clipped, ttnn.bfloat16), tuple(x.shape))
