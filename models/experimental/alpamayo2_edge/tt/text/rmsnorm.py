# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import TILE, norm_compute_config


class TtTextRMSNorm(LightweightModule):
    def __init__(self, device, state_dict, prefix, eps):
        super().__init__()
        self.eps = eps
        self.compute_config = norm_compute_config(device)
        # One tile row of the weight, broadcast over the sequence by the kernel.
        weight = state_dict[f"{prefix}weight"]
        self.weight = ttnn.as_tensor(
            weight.reshape(1, 1, -1).expand(1, TILE, -1),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def forward(self, x, memory_config):
        """Does not consume ``x``."""
        return ttnn.rms_norm(
            x,
            epsilon=self.eps,
            weight=self.weight,
            memory_config=memory_config,
            compute_kernel_config=self.compute_config,
        )
