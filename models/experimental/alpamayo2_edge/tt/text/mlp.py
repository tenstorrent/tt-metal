# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import matmul_compute_config
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    DECODE_FC1_MATMUL,
    DECODE_FC2_MATMUL,
    DECODE_MEMORY_CONFIG,
    PREFILL_FC1_MATMUL,
    PREFILL_FC2_MATMUL,
    PREFILL_MEMORY_CONFIG,
    prefill_grid,
)
from models.experimental.alpamayo2_edge.tt.text.decode_linear import TtDecodeLinear
from models.experimental.alpamayo2_edge.tt.weights import as_weight, linear_weight

# A program config's fused_activation takes the op, not the string ``ttnn.linear`` takes.
RELU = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)
RELU_SQUARE = [RELU, ttnn.UnaryWithParam(ttnn.UnaryOpType.SQUARE)]


class TtTextMLP(LightweightModule):
    """``fc2(relu(fc1(x)) ** 2)``, without biases."""

    def __init__(self, device, config, state_dict, prefix):
        super().__init__()
        fc1, fc2 = linear_weight(state_dict, f"{prefix}fc1"), linear_weight(state_dict, f"{prefix}fc2")
        # Prefill and decode each keep their own copy of the weights, as in TtTextAttention.
        self.fc1 = as_weight(fc1, device)
        self.fc2 = as_weight(fc2, device)
        self.fc1_decode = TtDecodeLinear(device, fc1, DECODE_FC1_MATMUL)
        self.fc2_decode = TtDecodeLinear(device, fc2, DECODE_FC2_MATMUL)
        self.hidden = config.hidden_size
        self.intermediate = config.intermediate_size
        self.compute_config = matmul_compute_config(device)
        self.prefill_grid = prefill_grid(device)

    def forward_prefill(self, x):
        """One prefill chunk ``x`` ``[1, 1, rows, hidden]``; does not consume ``x``.

        fc1 runs the rows in equal passes, as the batch dimension of a reshaped view of ``x``, with
        the relu fused; the square overwrites fc1's output so one intermediate is live.
        """
        rows = x.shape[-2]
        passes, pass_rows = PREFILL_FC1_MATMUL.passes(rows)
        h = ttnn.linear(
            ttnn.reshape(x, (1, passes, pass_rows, self.hidden)),
            self.fc1,
            memory_config=PREFILL_MEMORY_CONFIG,
            program_config=PREFILL_FC1_MATMUL.program_config(
                pass_rows, self.intermediate, self.prefill_grid, fused_activation=RELU
            ),
            compute_kernel_config=self.compute_config,
        )
        ttnn.square(h, output_tensor=h)
        h = ttnn.reshape(h, (1, 1, rows, self.intermediate))
        out = ttnn.linear(
            h,
            self.fc2,
            memory_config=PREFILL_MEMORY_CONFIG,
            program_config=PREFILL_FC2_MATMUL.program_config(rows, self.hidden, self.prefill_grid),
            compute_kernel_config=self.compute_config,
        )
        ttnn.deallocate(h)
        return out

    def forward_decode(self, x):
        """One token's rows ``x`` ``[1, 1, DECODE_ROWS, hidden]``; does not consume ``x``. fc1's output stays
        width-sharded, the layout fc2 reads, and the relu and square overwrite it in one op."""
        h = self.fc1_decode(x)
        ttnn.unary_chain(h, RELU_SQUARE, output_tensor=h)
        out_sharded = self.fc2_decode(h)
        ttnn.deallocate(h)
        out = ttnn.sharded_to_interleaved(out_sharded, DECODE_MEMORY_CONFIG)
        ttnn.deallocate(out_sharded)
        return out
