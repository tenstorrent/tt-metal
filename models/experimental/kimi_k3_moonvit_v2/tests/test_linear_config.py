# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""CPU: the linears' tuned blocks fit the device's worker grid.

The blocks were swept on a 12x10 grid. A P150 exposes an 11x10 compute grid, where the patch embed's
tuned `grid_x` does not fit and the attention output's circular buffers run into its L1 output, so
`_fit_2d_blocks` and `_fit_l1_output_blocks` refit them. These checks run without a device.
"""

from __future__ import annotations

import pytest

from models.experimental.kimi_k3_moonvit_v2.tt.linear import _fit_2d_blocks, _fit_l1_output_blocks
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import (
    MLP_FC1_BLOCKS,
    ONE_DEVICE_MAX_PATCHES,
    PATCH_EMBED_BLOCKS,
    WO_BLOCKS,
    MoonViTConfig,
)

CONFIG = MoonViTConfig()
ROW_TILES = ONE_DEVICE_MAX_PATCHES // 32
SWEPT_ROW_TILES = 16896 // 32  # the per-chip length the blocks were swept at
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
        _fit_2d_blocks(PATCH_EMBED_BLOCKS, 12, 10, SWEPT_ROW_TILES, OUT_FEATURES_TILES, IN_FEATURES_TILES)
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
    fitted = _fit_2d_blocks(PATCH_EMBED_BLOCKS, 11, 10, SWEPT_ROW_TILES, OUT_FEATURES_TILES, IN_FEATURES_TILES)
    assert fitted._replace(grid_x=PATCH_EMBED_BLOCKS.grid_x) == PATCH_EMBED_BLOCKS


@pytest.mark.parametrize("blocks", [WO_BLOCKS, MLP_FC1_BLOCKS], ids=["wo", "mlp_fc1"])
def test_l1_output_keeps_tuned_blocks_on_tuned_grid(blocks):
    assert _fit_l1_output_blocks(blocks, 12 * 10) == blocks


def test_l1_output_shrinks_only_the_row_block_on_p150_grid():
    assert _fit_l1_output_blocks(WO_BLOCKS, 11 * 10) == WO_BLOCKS._replace(m=4)
    assert _fit_l1_output_blocks(MLP_FC1_BLOCKS, 11 * 10) == MLP_FC1_BLOCKS
