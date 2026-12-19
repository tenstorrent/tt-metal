# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Matmul program configs: the 2D multicast ones the vision tower, the prefill and the action expert share,
the 1D multicast ones of the expert, and the DRAM-sharded decode ones."""

import math
from dataclasses import dataclass

import ttnn
from models.experimental.alpamayo2_edge.tt.model_config import DEST_TILES, TILE


@dataclass(frozen=True)
class MatmulConfig:
    """One matmul's 2D multicast program config.

    With ``transpose_mcast`` the rows run along the grid's x axis and the output columns along y; otherwise the
    other way round. Without a ``grid`` it runs on the grid passed to ``program_config``: the vision tower's
    residual grid or the text prefill's whole grid. Without an ``out_subblock_w`` the output subblock is the largest
    that divides a core's output row block, so one config serves blocks of several heights; with one, the subblock
    is as tall as the greatest common divisor of ``out_subblock_h`` and the row block, so a block of any height
    takes it. ``max_rows`` runs the rows in the equal passes of ``passes``, which the caller makes the batch
    dimension of the reshaped input. ``out_block_h`` splits each core's output block into row blocks of its greatest
    common divisor with the block's tile rows, so the fp32 accumulation buffer covers one row block.
    ``sharded_output`` writes the output block-sharded on the residual grid.
    """

    in0_block_w: int
    transpose_mcast: bool
    out_subblock_w: int | None = None
    out_subblock_h: int = 1
    grid: tuple[int, int] | None = None
    max_rows: int | None = None
    out_block_h: int | None = None
    sharded_output: bool = False

    def __post_init__(self):
        # The sharded output spec covers all rows as one pass.
        assert not (self.max_rows and self.sharded_output), "max_rows cannot be combined with sharded_output"
        # ttnn takes a sharded output's subblock taller than one tile only if it spans the core's whole
        # width, which the largest-subblock choice does not guarantee.
        assert self.out_subblock_w or not self.sharded_output, "a sharded output needs an explicit out_subblock_w"
        assert self.out_subblock_h == 1 or self.out_subblock_w, "out_subblock_h takes effect only with out_subblock_w"
        assert self.out_subblock_h == 1 or not self.sharded_output, "a sharded output takes one-tile-tall subblocks"

    def passes(self, rows: int) -> tuple[int, int]:
        """``(passes, rows per pass)``: the fewest equal passes of whole tiles, at most ``max_rows`` each."""
        assert rows % TILE == 0, f"{rows} rows are not whole tiles"
        passes = math.ceil(rows / self.max_rows) if self.max_rows else 1
        while rows % (passes * TILE):
            passes += 1
        return passes, rows // passes

    def program_config(self, rows: int, n: int, grid: ttnn.CoreGrid | None = None, fused_activation=None):
        """For ``rows`` rows of one pass and ``n`` output columns, on ``self.grid`` or else ``grid``."""
        assert self.grid or grid, "a config without a grid runs on the grid passed in"
        grid = self.grid or (grid.x, grid.y)
        mt, nt = rows // TILE, n // TILE
        m_cores, n_cores = grid if self.transpose_mcast else grid[::-1]
        per_core_M = math.ceil(mt / m_cores)
        per_core_N = math.ceil(nt / n_cores)
        out_block_h = math.gcd(per_core_M, self.out_block_h) if self.out_block_h else None
        if self.out_subblock_w:
            subblock_h, subblock_w = math.gcd(self.out_subblock_h, out_block_h or per_core_M), self.out_subblock_w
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


@dataclass(frozen=True)
class Matmul1DConfig:
    """One matmul's 1D multicast program config: the input goes to every core, and each core writes
    ``per_core_N`` output tile columns of all the rows. ``program_config`` takes an activation the
    matmul applies to its output after the bias, such as SiLU."""

    per_core_N: int
    in0_block_w: int

    def program_config(self, rows: int, n: int, grid: ttnn.CoreGrid, fused_activation=None):
        """For ``rows`` rows and ``n`` output columns, on cores of ``grid``."""
        mt, nt = rows // TILE, n // TILE
        cores = math.ceil(nt / self.per_core_N)
        assert cores <= grid.x * grid.y, f"{cores} cores for {nt} output tile columns exceed the {grid.x}x{grid.y} grid"
        subblock_h, subblock_w = largest_subblock(mt, self.per_core_N)
        return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
            compute_with_storage_grid_size=(grid.x, grid.y),
            in0_block_w=self.in0_block_w,
            out_subblock_h=subblock_h,
            out_subblock_w=subblock_w,
            per_core_M=mt,
            per_core_N=self.per_core_N,
            fuse_batch=True,
            fused_activation=fused_activation,
            mcast_in0=True,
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


@dataclass(frozen=True)
class DecodeMatmulConfig:
    """``input_cores`` is the activation's shard count and ``output_cores`` the output's, the input's when
    unset; ``workers_per_bank`` the cores reading each DRAM bank, ``in0_block_w`` the input tiles per
    streamed weight block."""

    input_cores: int
    workers_per_bank: int
    in0_block_w: int
    output_cores: int | None = None

    def program_config(self, rows: int, n: int):
        """For ``rows`` rows and ``n`` output columns; the pipeline takes no fused activation, so the caller
        runs it on the output."""
        return ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=self.in0_block_w,
            per_core_M=rows // TILE,
            per_core_N=n // TILE // (self.output_cores or self.input_cores),
            fused_activation=None,
            num_workers_per_dram_bank=self.workers_per_bank,
            use_multicore_pipeline=True,
        )
