# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import round_up_to_tile
from models.experimental.alpamayo2_edge.tt.vision.attention import TtVisionAttention
from models.experimental.alpamayo2_edge.tt.vision.layernorm import TtLayerNorm
from models.experimental.alpamayo2_edge.tt.vision.mlp import TtMLP


class TtVisionBlock(LightweightModule):
    """Pre-LN encoder layer: x + attn(ln1(x)), then + mlp(ln2(.))."""

    def __init__(self, device, config, state_dict, prefix):
        super().__init__()
        eps = config.layer_norm_eps
        self.layer_norm1 = TtLayerNorm(device, state_dict, f"{prefix}layer_norm1.", eps)
        self.self_attn = TtVisionAttention(device, config, state_dict, f"{prefix}self_attn.")
        self.layer_norm2 = TtLayerNorm(device, state_dict, f"{prefix}layer_norm2.", eps)
        self.mlp = TtMLP(
            device,
            state_dict,
            fc1=f"{prefix}mlp.fc1",
            fc2=f"{prefix}mlp.fc2",
            hidden_features=round_up_to_tile(config.intermediate_size),
        )

    def forward(self, x, cu_window_seqlens):
        h = self.layer_norm1(x)
        attn = self.self_attn(h, cu_window_seqlens)
        ttnn.deallocate(h)
        x = ttnn.add(x, attn, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(attn)

        h = self.layer_norm2(x)
        mlp = self.mlp(h)
        ttnn.deallocate(h)
        out = ttnn.add(x, mlp, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(mlp)
        ttnn.deallocate(x)
        return out
