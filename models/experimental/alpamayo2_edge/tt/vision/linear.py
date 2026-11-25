# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""``x @ w + b`` with an optional fused activation, on the 2D multicast matmul.

Each linear runs with its own ``MatmulConfig``: grid, block sizes, whether its rows
run in passes, and whether it writes block-sharded or interleaved L1.
"""

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.matmul_config import MatmulConfig
from models.experimental.alpamayo2_edge.tt.model_config import matmul_compute_config
from models.experimental.alpamayo2_edge.tt.weights import as_bias, as_weight
from models.experimental.alpamayo2_edge.tt.vision.model_config import ACTIVATION_MEMORY_CONFIG, sharded_memory_config


class TtVisionLinear(LightweightModule):
    def __init__(self, device, weight, bias, config: MatmulConfig, residual: ttnn.CoreGrid, activation=None):
        """``weight`` is ``[in, out]`` and ``bias`` ``[out]``, both already padded to whole tiles.
        ``residual`` is the residual grid, for configs that run or write on it."""
        super().__init__()
        self.k, self.n = weight.shape
        self.weight = as_weight(weight, device)
        self.bias = as_bias(bias, device)
        self.config = config
        self.activation = activation
        self.compute_config = matmul_compute_config(device)
        self.residual = residual

    def forward(self, x):
        """Does not consume ``x``."""
        rows = x.shape[-2]
        chunk = min(rows, self.config.max_rows or rows)
        assert rows % chunk == 0, f"{rows} rows do not split into passes of {chunk}"
        if rows > chunk:
            x = ttnn.reshape(x, (1, rows // chunk, chunk, self.k))
        out = ttnn.linear(
            x,
            self.weight,
            bias=self.bias,
            dtype=ttnn.bfloat16,
            memory_config=(
                sharded_memory_config(rows, self.n, self.residual)
                if self.config.sharded_output
                else ACTIVATION_MEMORY_CONFIG
            ),
            program_config=self.config.program_config(chunk, self.n, self.residual, self.activation),
            compute_kernel_config=self.compute_config,
        )
        if rows > chunk:
            out = ttnn.reshape(out, (1, 1, rows, self.n))
        return out
