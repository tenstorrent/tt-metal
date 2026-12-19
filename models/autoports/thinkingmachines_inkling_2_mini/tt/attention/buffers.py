# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Scratch space for the single-program TP4 attention stage."""

import ttnn

from ..layer import buffer


def attention_buffers(
    cores,
    *,
    fixed=False,
    low_gate=False,
    paired=False,
    float_ring=False,
    tiny_heads=False,
    cache_heads=False,
    prefetch_heads=False,
):
    if tiny_heads and not (paired and float_ring and low_gate and fixed):
        raise ValueError("Tiny-head buffers require paired precision control")
    if prefetch_heads and not tiny_heads:
        raise ValueError("Prefetched planes require 8x32 operands")
    if cache_heads and not tiny_heads:
        raise ValueError("Cached query heads require 8x32 operands")
    tile = ttnn.TileDescriptor(ttnn.Tile((8, 32))) if tiny_heads else None

    def heads(i, dtype, n):
        if not tiny_heads or i not in (18, 24, 25, 58):
            return buffer(cores, i, dtype, n)
        size = 1024 if i == 24 else 512
        return ttnn.CBDescriptor(
            total_size=n * size,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=size, tile=tile)],
        )

    def pv():
        if not (paired and float_ring):
            return buffer(cores, 27, ttnn.float32, 4)
        # PACK finishes reading the previous PV before splitting the
        # next operands. All plane reads retire before PV packing.
        return ttnn.CBDescriptor(
            total_size=(8 if prefetch_heads else 4) * (1024 if tiny_heads else 4096),
            core_ranges=cores,
            format_descriptors=(
                [
                    ttnn.CBFormatDescriptor(buffer_index=27, data_format=ttnn.float32, page_size=1024, tile=tile),
                    ttnn.CBFormatDescriptor(buffer_index=59, data_format=ttnn.bfloat16, page_size=512, tile=tile),
                ]
                if tiny_heads
                else [
                    ttnn.CBFormatDescriptor(buffer_index=27, data_format=ttnn.float32, page_size=4096),
                    ttnn.CBFormatDescriptor(buffer_index=59, data_format=ttnn.bfloat16, page_size=2048),
                ]
            ),
        )

    return (
        [
            heads(i, ttnn.bfloat16, n)
            for i, n in (
                (18, 9 if paired else 5),
                (21, 32),
                (22, 32),
                (23, 8),
                (25, 8 if paired else 4),
                (26, 5 + 2 * paired + 2 * float_ring),
                (31, 4),
            )
        ]
        + [
            pv() if i == 27 else heads(i, ttnn.float32, n)
            for i, n in (
                (19, 9 if float_ring else 6),
                (24, 8),
                (27, 4),
                (28, 9 if fixed else 1),
                (30, 8 if low_gate and not fixed else 7),
            )
        ]
        + [buffer(cores, 20, ttnn.uint32, 9)]
        + ([heads(58, ttnn.bfloat16, 40)] if cache_heads else [])
    )
