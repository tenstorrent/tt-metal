# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Long-context helpers: row-block mapping and concatenation of many device tensors.

Both are host loops that only dispatch device ops (slice / concat / the mapped function); no tensor
leaves the device.
"""

from __future__ import annotations

import ttnn

CONCAT_GROUP = 32  # inputs per ttnn.concat call


def concat_many(tensors: list[ttnn.Tensor], dim: int) -> ttnn.Tensor:
    """Concatenate any number of device tensors along `dim` (in groups of CONCAT_GROUP, then the
    groups), deallocating the inputs."""
    if len(tensors) == 1:
        return tensors[0]
    while len(tensors) > 1:
        merged = []
        for i in range(0, len(tensors), CONCAT_GROUP):
            group = tensors[i : i + CONCAT_GROUP]
            if len(group) == 1:
                merged.append(group[0])
                continue
            merged.append(ttnn.concat(group, dim=dim, memory_config=ttnn.DRAM_MEMORY_CONFIG))
            for t in group:
                ttnn.deallocate(t)
        tensors = merged
    return tensors[0]


def map_row_blocks(fn, x: ttnn.Tensor, rows_per_block: int | None) -> ttnn.Tensor:
    """fn applied to consecutive row blocks of x [1, 1, N, d] (a row-wise function), outputs concatenated.

    Bounds the DRAM of the fp32 intermediates (the MLP's [rows, 3584] gate/up) by the block instead of
    N. rows_per_block None or >= N: one call on x."""
    n, d = x.shape[-2], x.shape[-1]
    if rows_per_block is None or rows_per_block >= n:
        return fn(x)
    outs = []
    for start in range(0, n, rows_per_block):
        xb = ttnn.slice(x, (0, 0, start, 0), (1, 1, min(start + rows_per_block, n), d))
        outs.append(fn(xb))
        ttnn.deallocate(xb)
    return concat_many(outs, dim=2)
