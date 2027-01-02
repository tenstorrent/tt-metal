# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.demos.vision.segmentation.segformer.tt.common import (
    ATTENTION_BLOCK_SHARD_MIN_CHANNELS,
    TILE_SIZE,
    activation_core_grid,
    activation_memory_config,
    interleaved_linear_compute_config,
    largest_divisor_at_most,
    plan_core_grid,
    row_and_column_tiles,
    sharded_output_memory_config,
    to_sharded,
)

# The decoder's sharded linears run on up to this many columns of cores.
MLP_GRID_COLUMNS = 4
# Output tiles a matmul subblock may hold: the destination registers' bfloat16 capacity without fp32 accumulation.
MAX_SUBBLOCK_TILES = 8


def program_config(core_grid, shape, out_features, block):
    """Program config of a linear of shape's activation, sharded over core_grid, to out_features."""
    row_tiles, k_tiles = row_and_column_tiles(shape)
    n_tiles = out_features // TILE_SIZE
    if block:
        per_core_n = n_tiles // core_grid.x
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(core_grid.x, core_grid.y),
            in0_block_w=k_tiles // core_grid.x,
            out_subblock_h=1,
            out_subblock_w=largest_divisor_at_most(per_core_n, MAX_SUBBLOCK_TILES),
            per_core_M=row_tiles // core_grid.y,
            per_core_N=per_core_n,
            transpose_mcast=False,
            fused_activation=None,
        )
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=(core_grid.x, core_grid.y),
        in0_block_w=k_tiles,
        out_subblock_h=1,
        out_subblock_w=largest_divisor_at_most(n_tiles, MAX_SUBBLOCK_TILES),
        per_core_M=row_tiles // core_grid.num_cores,
        per_core_N=n_tiles,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=False,
    )


class TtSegformerMLP:
    def __init__(self, *, dram_plan):
        super().__init__()
        self.dram_plan = dram_plan

    def __call__(self, device, hidden_states: ttnn.Tensor, parameters):
        channels = hidden_states.shape[-1]
        out_features = parameters.proj.weight.shape[-1]
        block = channels >= ATTENTION_BLOCK_SHARD_MIN_CHANNELS

        hidden_states = ttnn.to_layout(hidden_states, ttnn.TILE_LAYOUT)

        # A block-sharded linear needs its input and output tiles to split evenly over the core columns.
        if self.dram_plan or (
            block and ((channels // TILE_SIZE) % MLP_GRID_COLUMNS or (out_features // TILE_SIZE) % MLP_GRID_COLUMNS)
        ):
            return ttnn.linear(
                hidden_states,
                parameters.proj.weight,
                bias=parameters.proj.bias,
                memory_config=activation_memory_config(self.dram_plan),
                core_grid=plan_core_grid(device),
                compute_kernel_config=interleaved_linear_compute_config(device),
            )

        core_grid = activation_core_grid(device, hidden_states.shape, block, max_x=MLP_GRID_COLUMNS)
        mm_prog_config = program_config(core_grid, hidden_states.shape, out_features, block)
        hidden_states = to_sharded(hidden_states, core_grid, block, self.dram_plan, dtype=ttnn.bfloat8_b)
        return ttnn.linear(
            hidden_states,
            parameters.proj.weight,
            bias=parameters.proj.bias,
            memory_config=sharded_output_memory_config(block, self.dram_plan),
            program_config=mm_prog_config,
            dtype=ttnn.bfloat8_b,
        )
