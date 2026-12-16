# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""``x @ w + b`` with an optional fused activation, on the 2D multicast matmul.

Each linear runs with its own ``MatmulConfig``: grid, block sizes, whether its rows
run in passes, and whether it writes block-sharded or interleaved L1.
"""

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.matmul_config import MatmulConfig
from models.experimental.alpamayo2_edge.tt.model_config import Precision
from models.experimental.alpamayo2_edge.tt.weights import as_bias, as_weight
from models.experimental.alpamayo2_edge.tt.vision.model_config import ACTIVATION_MEMORY_CONFIG, sharded_memory_config


class TtVisionLinear(LightweightModule):
    def __init__(
        self,
        device,
        weight,
        bias,
        config: MatmulConfig,
        residual: ttnn.CoreGrid,
        precision: Precision,
        activation=None,
    ):
        """``weight`` is ``[in, out]`` and ``bias`` ``[out]``, both already padded to whole tiles.
        ``residual`` is the residual grid, for configs that run or write on it."""
        super().__init__()
        self.k, self.n = weight.shape
        self.weight = as_weight(weight, device)
        self.bias = as_bias(bias, device)
        self.config = config
        self.activation = activation
        self.compute_config = precision.vision.compute_config(device)
        self.dtype = precision.vision_activations
        self.residual = residual

    def forward(self, x):
        """Does not consume ``x``."""
        rows = x.shape[-2]
        passes, pass_rows = self.config.passes(rows)
        if passes > 1:
            x = ttnn.reshape(x, (1, passes, pass_rows, self.k))
        out = ttnn.linear(
            x,
            self.weight,
            bias=self.bias,
            dtype=self.dtype,
            memory_config=(
                sharded_memory_config(rows, self.n, self.residual)
                if self.config.sharded_output
                else ACTIVATION_MEMORY_CONFIG
            ),
            program_config=self.config.program_config(pass_rows, self.n, self.residual, self.activation),
            compute_kernel_config=self.compute_config,
        )
        if passes > 1:
            out = ttnn.reshape(out, (1, 1, rows, self.n))
        return out
