# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Core set of the first n cores of a grid in row-major order."""

import os

import ttnn

#: rectangles instead of one range per core: dispatch writes binaries, CB configs and go signals once per range
MERGED = os.environ.get("PPLX_GDN_MERGED_CORES", "1") == "1"


def first_cores(gx: int, n: int) -> ttnn.CoreRangeSet:
    rng = lambda x0, y0, x1, y1: ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))
    if not MERGED:
        return ttnn.CoreRangeSet([rng(i % gx, i // gx, i % gx, i // gx) for i in range(n)])
    rows, rest = divmod(n, gx)
    return ttnn.CoreRangeSet(
        ([rng(0, 0, gx - 1, rows - 1)] if rows else []) + ([rng(0, rows, rest - 1, rows)] if rest else [])
    )
