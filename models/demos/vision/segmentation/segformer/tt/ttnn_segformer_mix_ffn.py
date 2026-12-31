# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.demos.vision.segmentation.segformer.tt.common import (
    activation_core_grid,
    activation_memory_config,
    sharded_output_memory_config,
    to_sharded,
)
from models.demos.vision.segmentation.segformer.tt.ttnn_segformer_dwconv import TtSegformerDWConv

# Inputs with at least this many channels are block-sharded; narrower ones are height-sharded.
BLOCK_SHARD_MIN_CHANNELS = 64


class TtSegformerMixFFN:
    def __init__(self, parameters, hidden_features, *, dram_plan):
        super().__init__()
        self.dram_plan = dram_plan
        self.dwconv = TtSegformerDWConv(parameters["dwconv"], hidden_features, dram_plan=dram_plan)

    def __call__(self, device, hidden_states: ttnn.Tensor, height: int, width: int, parameters):
        block = hidden_states.shape[-1] >= BLOCK_SHARD_MIN_CHANNELS
        core_grid = activation_core_grid(device, hidden_states.shape, block)

        hidden_states = ttnn.to_layout(hidden_states, ttnn.TILE_LAYOUT)

        # A height-sharded linear reads its interleaved input as it is.
        if block or self.dram_plan:
            hidden_states = to_sharded(hidden_states, core_grid, block, self.dram_plan, dtype=ttnn.bfloat8_b)

        hidden_states = ttnn.linear(
            hidden_states,
            parameters.dense1.weight,
            bias=parameters.dense1.bias,
            memory_config=sharded_output_memory_config(block, self.dram_plan),
            core_grid=core_grid,
            dtype=ttnn.bfloat8_b,
        )

        hidden_states, __, __ = self.dwconv(device, hidden_states, height, width)

        hidden_states = to_sharded(hidden_states, core_grid, block, self.dram_plan)
        hidden_states = ttnn.linear(
            hidden_states,
            parameters.dense2.weight,
            bias=parameters.dense2.bias,
            memory_config=sharded_output_memory_config(block, self.dram_plan),
            core_grid=core_grid,
            dtype=ttnn.bfloat8_b,
        )

        hidden_states = ttnn.to_memory_config(
            hidden_states, activation_memory_config(self.dram_plan), dtype=ttnn.bfloat8_b
        )
        return hidden_states
