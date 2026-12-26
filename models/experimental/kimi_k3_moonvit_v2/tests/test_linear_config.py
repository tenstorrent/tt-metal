# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""CPU: `_fit_2d_blocks` fits the patch embed `ttnn.linear` blocks to the device's worker grid.

The blocks were swept on a 12x10 grid. A P150 exposes an 11x10 compute grid, where the tuned
`grid_x` does not fit and the 2D matmul factory fatals before launch, so the grid is clamped and the
per-core block sizes are refit. These checks run without a device.
"""

from __future__ import annotations

import pytest

from models.experimental.kimi_k3_moonvit_v2.tt.linear import _fit_2d_blocks
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import (
    PATCH_EMBED_BLOCKS,
    RING_MAX_PATCHES,
    RING_SIZE,
    MoonViTConfig,
)

CONFIG = MoonViTConfig()
ROW_TILES = RING_MAX_PATCHES // RING_SIZE // 32
OUT_FEATURES_TILES = CONFIG.hidden_size // 32
IN_FEATURES_TILES = CONFIG.padded_patch_dim // 32


def assert_legal(blocks, grid_x: int, grid_y: int) -> None:
    """The 2D matmul program config's block and subblock constraints for `ROW_TILES`."""
    assert blocks.grid_x <= grid_x and blocks.grid_y <= grid_y
    per_core_rows = -(-ROW_TILES // blocks.grid_y)
    per_core_columns = -(-OUT_FEATURES_TILES // blocks.grid_x)
    assert per_core_rows % blocks.out_block_h == 0
    assert per_core_columns % blocks.out_block_w == 0
    assert blocks.out_block_h % blocks.subblock_h == 0
    assert blocks.out_block_w % blocks.subblock_w == 0
    assert IN_FEATURES_TILES % blocks.in0_block_w == 0
    assert blocks.subblock_h * blocks.subblock_w <= 4


def test_keeps_tuned_blocks_on_tuned_grid():
    assert (
        _fit_2d_blocks(PATCH_EMBED_BLOCKS, 12, 10, ROW_TILES, OUT_FEATURES_TILES, IN_FEATURES_TILES)
        == PATCH_EMBED_BLOCKS
    )


@pytest.mark.parametrize("grid_x,grid_y", [(11, 10), (8, 7), (5, 5)])
def test_fits_narrower_grids(grid_x, grid_y):
    fitted = _fit_2d_blocks(PATCH_EMBED_BLOCKS, grid_x, grid_y, ROW_TILES, OUT_FEATURES_TILES, IN_FEATURES_TILES)
    assert fitted.grid_x == min(PATCH_EMBED_BLOCKS.grid_x, grid_x)
    assert fitted.grid_y == min(PATCH_EMBED_BLOCKS.grid_y, grid_y)
    assert_legal(fitted, grid_x, grid_y)


def test_p150_grid_clamps_only_grid_x():
    """A P150's 11x10 grid: only `grid_x` shrinks, the block sizes stay at their tuned values."""
    fitted = _fit_2d_blocks(PATCH_EMBED_BLOCKS, 11, 10, ROW_TILES, OUT_FEATURES_TILES, IN_FEATURES_TILES)
    assert fitted._replace(grid_x=PATCH_EMBED_BLOCKS.grid_x) == PATCH_EMBED_BLOCKS
