# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.vision.model_config import (
    ACTIVATION_MEMORY_CONFIG,
    residual_grid,
    sharded_memory_config,
)
from models.experimental.alpamayo2_edge.tt.vision.encoder_layer import TtVisionEncoderLayer
from models.experimental.alpamayo2_edge.tt.vision.layernorm import TtVisionLayerNorm


class TtVisionEncoder(LightweightModule):
    """``config.num_hidden_layers`` encoder layers followed by the post-LayerNorm."""

    def __init__(self, device, config, state_dict):
        super().__init__()
        self.residual = residual_grid(device, config.hidden_size)
        self.layers = [
            TtVisionEncoderLayer(device, config, state_dict, f"encoder.layers.{i}.")
            for i in range(config.num_hidden_layers)
        ]
        self.post_layernorm = TtVisionLayerNorm(device, state_dict, "post_layernorm.", config.layer_norm_eps)

    def forward(self, x, layout):
        """``x`` ``[1, 1, S, hidden]`` interleaved; it is consumed. The output is interleaved too, for the projector."""
        sharded = ttnn.interleaved_to_sharded(x, sharded_memory_config(x.shape[-2], x.shape[-1], self.residual))
        ttnn.deallocate(x)
        x = sharded
        for layer in self.layers:
            x = layer(x, layout)
        normed = self.post_layernorm(x)
        ttnn.deallocate(x)
        out = ttnn.sharded_to_interleaved(normed, ACTIVATION_MEMORY_CONFIG)
        ttnn.deallocate(normed)
        return out
