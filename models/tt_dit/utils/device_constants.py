# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Per-chip constants for keying tables by device."""

from __future__ import annotations

import ttnn
from models.common.utility_functions import is_blackhole

# compute_with_storage_grid_size() of each chip, as (x, y).
BLACKHOLE_COMPUTE_GRID = (12, 10)
WORMHOLE_COMPUTE_GRID = (8, 9)

# all_gather_minimal_matmul_async's default num_buffers_per_channel on each chip.
BLACKHOLE_AGMM_NUM_BUFFERS_PER_CHANNEL = 24
WORMHOLE_AGMM_NUM_BUFFERS_PER_CHANNEL = 48


def compute_grid_key(grid: ttnn.CoreCoord) -> tuple[int, int]:
    """`grid` as the (x, y) tuple that per-grid tables are keyed by."""
    return (grid.x, grid.y)


def agmm_num_buffers_per_channel() -> int:
    """The default `num_buffers_per_channel` of all_gather_minimal_matmul_async on this chip."""
    return BLACKHOLE_AGMM_NUM_BUFFERS_PER_CHANNEL if is_blackhole() else WORMHOLE_AGMM_NUM_BUFFERS_PER_CHANNEL
