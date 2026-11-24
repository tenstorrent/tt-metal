# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import round_up_to_tile
from models.experimental.alpamayo2_edge.tt.vision.model_config import FC1_MATMUL, FC2_MATMUL, residual_grid
from models.experimental.alpamayo2_edge.tt.vision.attention import TtVisionAttention
from models.experimental.alpamayo2_edge.tt.vision.layernorm import TtVisionLayerNorm
from models.experimental.alpamayo2_edge.tt.vision.mlp import TtVisionMLP


class TtVisionEncoderLayer(LightweightModule):
    """Pre-LN encoder layer: x + attn(ln1(x)), then + mlp(ln2(.))."""

    def __init__(self, device, config, state_dict, prefix):
        super().__init__()
        eps = config.layer_norm_eps
        self.layer_norm1 = TtVisionLayerNorm(device, state_dict, f"{prefix}layer_norm1.", eps)
        self.self_attn = TtVisionAttention(device, config, state_dict, f"{prefix}self_attn.")
        self.layer_norm2 = TtVisionLayerNorm(device, state_dict, f"{prefix}layer_norm2.", eps)
        self.mlp = TtVisionMLP(
            device,
            state_dict,
            fc1=f"{prefix}mlp.fc1",
            fc2=f"{prefix}mlp.fc2",
            hidden_features=round_up_to_tile(config.intermediate_size),
            fc1_config=FC1_MATMUL,
            fc2_config=FC2_MATMUL,
            residual=residual_grid(device, config.hidden_size),
        )

    def forward(self, x, layout):
        """``x`` is the residual stream, block-sharded; so is the output. Consumes ``x``."""
        attn = self.self_attn(self.layer_norm1(x), layout)
        h = ttnn.add(x, attn, memory_config=x.memory_config())
        ttnn.deallocate(attn)
        ttnn.deallocate(x)

        mlp = self.mlp(self.layer_norm2(h))
        out = ttnn.add(h, mlp, memory_config=h.memory_config())
        ttnn.deallocate(mlp)
        ttnn.deallocate(h)
        return out
