# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""2D multicast matmul program configs, shared by the vision tower and the language model."""

import math
from dataclasses import dataclass

import ttnn
from models.experimental.alpamayo2_edge.tt.model_config import TILE

# Output tiles the fp32 destination register holds, the bound on an output subblock.
DEST_TILES = 4


@dataclass(frozen=True)
class MatmulConfig:
    """One matmul's 2D multicast program config.

    With ``transpose_mcast`` the rows run along the grid's x axis and the output
    columns along y, matching the residual grid's column-major shards; otherwise
    the other way round. Without a ``grid`` it runs on the residual grid. Without an
    ``out_subblock_w`` the output subblock is the largest that divides a core's block,
    so one config serves blocks of several heights. ``max_rows`` runs the rows in
    equal passes of at most that many, as the batch dimension of the reshaped input.
    ``out_block_h`` splits each core's output block into row blocks of its greatest
    common divisor with the block's tile rows, so the fp32 accumulation buffer covers
    one row block. ``sharded_output`` writes the output block-sharded on the residual
    grid.
    """

    in0_block_w: int
    transpose_mcast: bool
    out_subblock_w: int | None = None
    grid: tuple[int, int] | None = None
    max_rows: int | None = None
    out_block_h: int | None = None
    sharded_output: bool = False

    def __post_init__(self):
        # The sharded output spec covers all rows as one pass.
        assert not (self.max_rows and self.sharded_output), "max_rows cannot be combined with sharded_output"

    def program_config(self, rows: int, n: int, residual: ttnn.CoreGrid | None = None, fused_activation=None):
        assert self.grid or residual, "a config without a grid runs on the residual grid"
        grid = self.grid or (residual.x, residual.y)
        mt, nt = rows // TILE, n // TILE
        m_cores, n_cores = grid if self.transpose_mcast else grid[::-1]
        per_core_M = math.ceil(mt / m_cores)
        per_core_N = math.ceil(nt / n_cores)
        out_block_h = math.gcd(per_core_M, self.out_block_h) if self.out_block_h else None
        if self.out_subblock_w:
            subblock_h, subblock_w = 1, self.out_subblock_w
        else:
            subblock_h, subblock_w = largest_subblock(out_block_h or per_core_M, per_core_N)
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=grid,
            in0_block_w=self.in0_block_w,
            out_subblock_h=subblock_h,
            out_subblock_w=subblock_w,
            out_block_h=out_block_h,
            out_block_w=per_core_N if out_block_h else None,
            per_core_M=per_core_M,
            per_core_N=per_core_N,
            transpose_mcast=self.transpose_mcast,
            fused_activation=fused_activation,
            fuse_batch=self.max_rows is None,
        )


def largest_subblock(block_h: int, block_w: int) -> tuple[int, int]:
    """The ``(h, w)`` of most tiles, the wider on a tie, that divides a ``block_h`` x ``block_w`` block and
    fits the destination register."""
    return max(
        (
            (h, w)
            for h in range(1, DEST_TILES + 1)
            for w in range(1, DEST_TILES + 1)
            if h * w <= DEST_TILES and block_h % h == 0 and block_w % w == 0
        ),
        key=lambda hw: (hw[0] * hw[1], hw[1]),
    )
