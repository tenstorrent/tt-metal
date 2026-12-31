# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.demos.vision.segmentation.segformer.tt.common import (
    ATTENTION_BLOCK_SHARD_MIN_CHANNELS,
    activation_core_grid,
    activation_memory_config,
    sharded_output_memory_config,
    to_sharded,
)


class TtSegformerSelfOutput:
    def __init__(self, *, dram_plan):
        super().__init__()
        self.dram_plan = dram_plan

    def __call__(self, device, hidden_states: ttnn.Tensor, parameters):
        block = hidden_states.shape[-1] >= ATTENTION_BLOCK_SHARD_MIN_CHANNELS
        core_grid = activation_core_grid(device, hidden_states.shape, block)

        hidden_states = to_sharded(hidden_states, core_grid, block, self.dram_plan, dtype=ttnn.bfloat8_b)
        hidden_states = ttnn.linear(
            hidden_states,
            parameters.dense.weight,
            bias=parameters.dense.bias,
            memory_config=sharded_output_memory_config(block, self.dram_plan),
            core_grid=core_grid,
            dtype=ttnn.bfloat8_b,
        )

        hidden_states = ttnn.to_memory_config(
            hidden_states, activation_memory_config(self.dram_plan), dtype=ttnn.bfloat8_b
        )

        return hidden_states
