# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.experimental.alpamayo2_edge.common.config import VisionConfig
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import Precision, norm_compute_config
from models.experimental.alpamayo2_edge.tt.vision.model_config import (
    ACTIVATION_MEMORY_CONFIG,
    residual_layernorm_program_config,
)
from models.experimental.alpamayo2_edge.tt.weights import as_norm_weight


class TtVisionLayerNorm(LightweightModule):
    def __init__(
        self, device, config: VisionConfig, precision: Precision, state_dict, prefix, eps: float | None = None
    ):
        """``eps`` defaults to the encoder's; the patch merger's norm has its own. Accumulates as the vision
        matmuls do."""
        super().__init__()
        self.eps = config.eps if eps is None else eps
        self.compute_config = norm_compute_config(device, precision.vision.fp32_accumulation)
        self.weight = as_norm_weight(state_dict[f"{prefix}weight"], device)
        self.bias = as_norm_weight(state_dict[f"{prefix}bias"], device)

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
