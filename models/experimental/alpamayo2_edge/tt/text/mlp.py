# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import matmul_compute_config
from models.experimental.alpamayo2_edge.tt.weights import as_weight, linear_weight


class TtTextMLP(LightweightModule):
    """``fc2(relu(fc1(x)) ** 2)``, without biases."""

    def __init__(self, device, config, state_dict, prefix):
        super().__init__()
        self.fc1 = as_weight(linear_weight(state_dict, f"{prefix}fc1"), device)
        self.fc2 = as_weight(linear_weight(state_dict, f"{prefix}fc2"), device)
        self.compute_config = matmul_compute_config(device)

    def forward(self, x, memory_config):
        """Does not consume ``x``."""
        h = ttnn.linear(
            x, self.fc1, activation="relu", memory_config=memory_config, compute_kernel_config=self.compute_config
        )
        squared = ttnn.square(h, memory_config=memory_config)
        ttnn.deallocate(h)
        out = ttnn.linear(squared, self.fc2, memory_config=memory_config, compute_kernel_config=self.compute_config)
        ttnn.deallocate(squared)
        return out
