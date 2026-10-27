# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of down_program_config: when the expert down projection takes the swept 2D multicast config and
when it falls back to the default matmul config (None). No device."""

import pytest

import ttnn
from models.demos.qwen38_flash_next.tt.moe import (
    DOWN_GRID_COLS,
    DOWN_GRID_ROWS,
    DOWN_MAX_TOKENS_PER_ROW,
    down_program_config,
)

HIDDEN, INTER = 2560, 640  # Qwen3.8-Flash-Next
EP_SIZE = 8  # dispatch rows of the Galaxy mesh: m = EP_SIZE * n dispatched rows per chip
TILE = ttnn.TILE_SIZE
ROOMY_GRID = ttnn.CoreCoord(DOWN_GRID_COLS + 1, DOWN_GRID_ROWS + 2)


@pytest.mark.parametrize("n", [32, DOWN_MAX_TOKENS_PER_ROW])
def test_swept_sizes_take_the_2d_config(n):
    m = EP_SIZE * n
    config = down_program_config(n, m, INTER, HIDDEN, ROOMY_GRID)
    assert isinstance(config, ttnn.MatmulMultiCoreReuseMultiCastProgramConfig)
    assert (config.compute_with_storage_grid_size.x, config.compute_with_storage_grid_size.y) == (
        DOWN_GRID_COLS,
        DOWN_GRID_ROWS,
    )
    assert config.per_core_M * DOWN_GRID_ROWS * TILE == m
    assert config.per_core_N * DOWN_GRID_COLS * TILE == HIDDEN
    assert config.per_core_N % config.out_subblock_w == 0


@pytest.mark.parametrize(
    "n, m, inter, hidden",
    [
        # Past the largest swept size, though the shape splits over the grid (m = 1280 = 40 tiles).
        (DOWN_MAX_TOKENS_PER_ROW + 32, EP_SIZE * (DOWN_MAX_TOKENS_PER_ROW + 32), INTER, HIDDEN),
        # Decode with one token per row: m = 8 rows, not a whole tile.
        (1, EP_SIZE, INTER, HIDDEN),
        # m = 288 rows = 9 tiles, which do not split over 8 grid rows.
        (36, EP_SIZE * 36, INTER, HIDDEN),
        # hidden = 64 tiles, which do not split over 10 grid columns.
        (32, EP_SIZE * 32, INTER, 64 * TILE),
        # inter = 15 tiles, not a multiple of in0_block_w (10).
        (32, EP_SIZE * 32, 15 * TILE, HIDDEN),
    ],
    ids=[
        "past_swept_n",
        "decode_partial_tile",
        "m_not_split_over_rows",
        "hidden_not_split_over_cols",
        "inter_not_block",
    ],
)
def test_other_shapes_fall_back_to_the_default(n, m, inter, hidden):
    assert down_program_config(n, m, inter, hidden, ROOMY_GRID) is None


@pytest.mark.parametrize(
    "device_grid",
    [
        ttnn.CoreCoord(DOWN_GRID_COLS - 1, DOWN_GRID_ROWS + 2),
        ttnn.CoreCoord(DOWN_GRID_COLS + 1, DOWN_GRID_ROWS - 1),
    ],
    ids=["too_few_columns", "too_few_rows"],
)
def test_smaller_device_grid_falls_back_to_the_default(device_grid):
    n = 32
    assert down_program_config(n, EP_SIZE * n, INTER, HIDDEN, device_grid) is None


def test_exact_grid_is_enough():
    n = 32
    assert (
        down_program_config(n, EP_SIZE * n, INTER, HIDDEN, ttnn.CoreCoord(DOWN_GRID_COLS, DOWN_GRID_ROWS)) is not None
    )
