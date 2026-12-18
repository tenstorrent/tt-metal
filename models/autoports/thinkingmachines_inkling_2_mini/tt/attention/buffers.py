# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Scratch space for the single-program TP4 attention stage."""

import ttnn

from ..layer import buffer


def attention_buffers(cores, *, fixed=False, low_gate=False, paired=False, float_ring=False):
    return (
        [
            buffer(cores, i, ttnn.bfloat16, n)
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
            buffer(cores, i, ttnn.float32, n)
            for i, n in (
                (19, 9 if float_ring else 6),
                (24, 8),
                (27, 4),
                (28, 9 if fixed else 1),
                (30, 8 if low_gate and not fixed else 7),
            )
        ]
        + [buffer(cores, 20, ttnn.uint32, 9)]
    )
