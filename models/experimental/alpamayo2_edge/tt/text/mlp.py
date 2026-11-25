# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import matmul_compute_config
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    DECODE_MEMORY_CONFIG,
    PREFILL_FC1_MATMUL,
    PREFILL_FC2_MATMUL,
    PREFILL_MEMORY_CONFIG,
)
from models.experimental.alpamayo2_edge.tt.weights import as_weight, linear_weight

RELU = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)


class TtTextMLP(LightweightModule):
    """``fc2(relu(fc1(x)) ** 2)``, without biases."""

    def __init__(self, device, config, state_dict, prefix):
        super().__init__()
        self.fc1 = as_weight(linear_weight(state_dict, f"{prefix}fc1"), device)
        self.fc2 = as_weight(linear_weight(state_dict, f"{prefix}fc2"), device)
        self.hidden = config.hidden_size
        self.intermediate = config.intermediate_size
        self.compute_config = matmul_compute_config(device)

    def forward_prefill(self, x):
        """One prefill chunk ``x`` ``[1, 1, rows, hidden]``; does not consume ``x``. The relu runs in fc1."""
        rows = x.shape[-2]
        h = ttnn.linear(
            x,
            self.fc1,
            memory_config=PREFILL_MEMORY_CONFIG,
            program_config=PREFILL_FC1_MATMUL.program_config(rows, self.intermediate, fused_activation=RELU),
            compute_kernel_config=self.compute_config,
        )
        squared = ttnn.square(h, memory_config=PREFILL_MEMORY_CONFIG)
        ttnn.deallocate(h)
        out = ttnn.linear(
            squared,
            self.fc2,
            memory_config=PREFILL_MEMORY_CONFIG,
            program_config=PREFILL_FC2_MATMUL.program_config(rows, self.hidden),
            compute_kernel_config=self.compute_config,
        )
        ttnn.deallocate(squared)
        return out

    def forward_decode(self, x):
        """One token's rows ``x`` ``[1, 1, DECODE_ROWS, hidden]``; does not consume ``x``."""
        h = ttnn.linear(
            x,
            self.fc1,
            activation="relu",
            memory_config=DECODE_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
        squared = ttnn.square(h, memory_config=DECODE_MEMORY_CONFIG)
        ttnn.deallocate(h)
        out = ttnn.linear(
            squared, self.fc2, memory_config=DECODE_MEMORY_CONFIG, compute_kernel_config=self.compute_config
        )
        ttnn.deallocate(squared)
        return out
