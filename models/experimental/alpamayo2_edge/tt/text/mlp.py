# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.experimental.alpamayo2_edge.common.config import TextConfig
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import RELU, RELU_SQUARE, Precision
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    DECODE_FC1_MATMUL,
    PREFILL_MEMORY_CONFIG,
    check_fc1_pass_fits,
    decode_fc1_output_dtype,
    decode_fc2_matmul,
    decode_linear_compute_config,
    prefill_fc1_matmul,
    prefill_fc2_matmul,
    prefill_grid,
    prefill_output_dtype,
)
from models.experimental.alpamayo2_edge.tt.text.decode_linear import TtDecodeLinear
from models.experimental.alpamayo2_edge.tt.weights import as_weight, linear_weight

# A program config's fused_activation takes the op, not the string ``ttnn.linear`` takes.


class TtTextMLP(LightweightModule):
    """``fc2(relu(fc1(x)) ** 2)``, without biases."""

    def __init__(self, device, config: TextConfig, precision: Precision, state_dict, prefix):
        super().__init__()
        fc1, fc2 = linear_weight(state_dict, f"{prefix}fc1"), linear_weight(state_dict, f"{prefix}fc2")
        # Prefill and decode each keep their own copy of the weights, as in TtTextAttention.
        self.fc1 = as_weight(fc1, device)
        self.fc2 = as_weight(fc2, device)
        decode_compute = decode_linear_compute_config(device, precision.decode)
        self.fc1_decode = TtDecodeLinear(
            device,
            fc1,
            DECODE_FC1_MATMUL,
            precision.decode_weights,
            decode_compute,
            output_dtype=decode_fc1_output_dtype(precision.decode),
        )
        fc2_config = decode_fc2_matmul(precision.decode_weights)
        self.fc2_decode = TtDecodeLinear(device, fc2, fc2_config, precision.decode_weights, decode_compute)
        # fc1 writes the intermediate on DECODE_FC1_MATMUL's output cores; fc2 may read it from others.
        self.reshard_fc2_input = fc2_config.input_cores != DECODE_FC1_MATMUL.output_cores
        self.hidden = config.hidden
        self.intermediate = config.mlp
        self.prefill_compute_config = precision.prefill.compute_config(device)
        self.prefill_fc1 = prefill_fc1_matmul(precision.prefill)
        self.prefill_fc2 = prefill_fc2_matmul(precision.prefill)
        self.prefill_intermediate_dtype = prefill_output_dtype(precision.prefill)
        self.prefill_grid = prefill_grid(device)
        check_fc1_pass_fits(self.prefill_fc1, self.prefill_grid)

    def forward_prefill(self, x):
        """One prefill chunk ``x`` ``[1, 1, rows, hidden]``; consumes ``x``.

        fc1 runs the rows in equal passes, as the batch dimension of a reshaped view of ``x``, with
        the relu fused; the square overwrites fc1's output so one intermediate is live. ``x`` is freed
        before fc2, for which a whole chunk's intermediate leaves no room in L1 otherwise.
        """
        rows = x.shape[-2]
        passes, pass_rows = self.prefill_fc1.passes(rows)
        h = ttnn.linear(
            ttnn.reshape(x, (1, passes, pass_rows, self.hidden)),
            self.fc1,
            memory_config=PREFILL_MEMORY_CONFIG,
            dtype=self.prefill_intermediate_dtype,
            program_config=self.prefill_fc1.program_config(
                pass_rows, self.intermediate, self.prefill_grid, fused_activation=RELU
            ),
            compute_kernel_config=self.prefill_compute_config,
        )
        ttnn.deallocate(x)
        ttnn.square(h, output_tensor=h)
        h = ttnn.reshape(h, (1, 1, rows, self.intermediate))
        out = ttnn.linear(
            h,
            self.fc2,
            memory_config=PREFILL_MEMORY_CONFIG,
            program_config=self.prefill_fc2.program_config(rows, self.hidden, self.prefill_grid),
            compute_kernel_config=self.prefill_compute_config,
        )
        ttnn.deallocate(h)
        return out

    def forward_decode(self, x):
        """One token's rows ``x`` ``[1, 1, DECODE_ROWS, hidden]``, sharded as the decode residual, as is the
        output; consumes ``x``, as ``forward_prefill`` does. fc1's output stays width-sharded and the relu and
        square overwrite it in one op."""
        h = self.fc1_decode(x)
        ttnn.deallocate(x)
        ttnn.unary_chain(h, RELU_SQUARE, output_tensor=h)
        if self.reshard_fc2_input:
            resharded = ttnn.to_memory_config(h, self.fc2_decode.input_memory_config)
            ttnn.deallocate(h)
            h = resharded
        out = self.fc2_decode(h)
        ttnn.deallocate(h)
        return out
