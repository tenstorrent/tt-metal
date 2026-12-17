# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.common.config import TextConfig
from models.experimental.alpamayo2_edge.tt.expert.model_config import (
    EXPERT_FC1_MATMUL,
    EXPERT_FC2_MATMUL,
    EXPERT_MEMORY_CONFIG,
    expert_residual_memory_config,
)
from models.experimental.alpamayo2_edge.tt.model_config import RELU_SQUARE, Precision
from models.experimental.alpamayo2_edge.tt.weights import as_weight, linear_weight


class TtExpertMLP(LightweightModule):
    """The language model's ``fc2(relu(fc1(x)) ** 2)`` at the expert's width, over its action tokens."""

    def __init__(self, device, config: TextConfig, precision: Precision, state_dict, prefix):
        super().__init__()
        fc1 = linear_weight(state_dict, f"{prefix}fc1")
        assert fc1.shape[-1] == config.mlp, f"fc1 is {fc1.shape[-1]} wide, the config's MLP {config.mlp}"
        self.fc1 = as_weight(fc1, device, precision.expert_weights)
        self.fc2 = as_weight(linear_weight(state_dict, f"{prefix}fc2"), device, precision.expert_weights)
        grid = device.compute_with_storage_grid_size()
        self.grid = ttnn.CoreGrid(x=grid.x, y=grid.y)
        self.compute_config = precision.expert.compute_config(device)

    def forward(self, x):
        """Does not consume ``x``; the relu and square overwrite fc1's output in one op."""
        rows = x.shape[-2]
        h = ttnn.linear(
            x,
            self.fc1,
            program_config=EXPERT_FC1_MATMUL.program_config(rows, self.fc1.shape[-1], self.grid),
            memory_config=EXPERT_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        ttnn.unary_chain(h, RELU_SQUARE, output_tensor=h)
        out = ttnn.linear(
            h,
            self.fc2,
            program_config=EXPERT_FC2_MATMUL.program_config(rows, self.fc2.shape[-1]),
            memory_config=expert_residual_memory_config(rows, self.fc2.shape[-1]),
            compute_kernel_config=self.compute_config,
        )
        ttnn.deallocate(h)
        return out
