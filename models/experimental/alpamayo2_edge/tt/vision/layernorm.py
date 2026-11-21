# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import ACTIVATION_MEMORY_CONFIG, TILE, norm_compute_config


class TtLayerNorm(LightweightModule):
    def __init__(self, device, state_dict, prefix, eps):
        super().__init__()
        self.eps = eps
        self.compute_config = norm_compute_config(device)

        def param(name):
            # One tile row of the parameter, broadcast over the sequence by the kernel.
            value = state_dict[f"{prefix}{name}"]
            return ttnn.as_tensor(
                value.reshape(1, 1, -1).expand(1, TILE, -1),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        self.weight = param("weight")
        self.bias = param("bias")

    def forward(self, x):
        return ttnn.layer_norm(
            x,
            epsilon=self.eps,
            weight=self.weight,
            bias=self.bias,
            memory_config=ACTIVATION_MEMORY_CONFIG,
            compute_kernel_config=self.compute_config,
        )
