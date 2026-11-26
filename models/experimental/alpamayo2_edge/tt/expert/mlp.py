# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.expert.model_config import EXPERT_MEMORY_CONFIG
from models.experimental.alpamayo2_edge.tt.model_config import matmul_compute_config
from models.experimental.alpamayo2_edge.tt.text.mlp import RELU_SQUARE
from models.experimental.alpamayo2_edge.tt.weights import as_weight, linear_weight


class TtExpertMLP(LightweightModule):
    """The language model's ``fc2(relu(fc1(x)) ** 2)`` at the expert's width, over its action tokens."""

    def __init__(self, device, state_dict, prefix):
        super().__init__()
        self.fc1 = as_weight(linear_weight(state_dict, f"{prefix}fc1"), device)
        self.fc2 = as_weight(linear_weight(state_dict, f"{prefix}fc2"), device)
        self.compute_config = matmul_compute_config(device)

    def forward(self, x):
        """Does not consume ``x``; the relu and square overwrite fc1's output in one op."""
        h = ttnn.linear(x, self.fc1, memory_config=EXPERT_MEMORY_CONFIG, compute_kernel_config=self.compute_config)
        ttnn.unary_chain(h, RELU_SQUARE, output_tensor=h)
        out = ttnn.linear(h, self.fc2, memory_config=EXPERT_MEMORY_CONFIG, compute_kernel_config=self.compute_config)
        ttnn.deallocate(h)
        return out
