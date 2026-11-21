# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import residual_memory_config
from models.experimental.alpamayo2_edge.tt.vision.block import TtVisionBlock, unshard
from models.experimental.alpamayo2_edge.tt.vision.layernorm import TtLayerNorm


class TtVisionEncoder(LightweightModule):
    """``config.num_hidden_layers`` encoder layers followed by the post-LayerNorm."""

    def __init__(self, device, config, state_dict):
        super().__init__()
        self.layers = [
            TtVisionBlock(device, config, state_dict, f"encoder.layers.{i}.") for i in range(config.num_hidden_layers)
        ]
        self.post_layernorm = TtLayerNorm(device, state_dict, "post_layernorm.", config.layer_norm_eps)

    def forward(self, x, cu_window_seqlens):
        """``x`` ``[1, 1, S, hidden]`` interleaved; it is consumed. The output is interleaved too."""
        sharded = ttnn.interleaved_to_sharded(x, residual_memory_config(x.shape[-2], x.shape[-1]))
        ttnn.deallocate(x)
        x = sharded
        for layer in self.layers:
            out = layer(x, cu_window_seqlens)
            ttnn.deallocate(x)
            x = out
        out = self.post_layernorm(x)
        ttnn.deallocate(x)
        return unshard(out)
