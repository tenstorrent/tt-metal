# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import TILE, norm_compute_config
from models.experimental.alpamayo2_edge.tt.vision.model_config import (
    ACTIVATION_MEMORY_CONFIG,
    residual_layernorm_program_config,
)


class TtVisionLayerNorm(LightweightModule):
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
        """An input sharded like the residual stream is normalized in its shards and keeps them;
        an interleaved input comes back interleaved in L1. Does not consume ``x``."""
        program_config = None
        if x.is_sharded():
            shards = x.memory_config().shard_spec.grid.bounding_box().grid_size()
            program_config = residual_layernorm_program_config(
                x.shape[-2], x.shape[-1], ttnn.CoreGrid(x=shards.x, y=shards.y)
            )
        return ttnn.layer_norm(
            x,
            epsilon=self.eps,
            weight=self.weight,
            bias=self.bias,
            memory_config=x.memory_config() if program_config else ACTIVATION_MEMORY_CONFIG,
            program_config=program_config,
            compute_kernel_config=self.compute_config,
        )
