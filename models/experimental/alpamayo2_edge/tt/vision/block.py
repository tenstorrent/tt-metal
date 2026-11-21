# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import (
    ACTIVATION_MEMORY_CONFIG,
    FC1_MATMUL,
    FC2_MATMUL,
    round_up_to_tile,
)
from models.experimental.alpamayo2_edge.tt.vision.attention import TtVisionAttention
from models.experimental.alpamayo2_edge.tt.vision.layernorm import TtLayerNorm
from models.experimental.alpamayo2_edge.tt.vision.mlp import TtMLP


def unshard(x):
    """Interleaved copy of a residual-stream tensor, for the QKV matmul and the projector."""
    out = ttnn.sharded_to_interleaved(x, ACTIVATION_MEMORY_CONFIG)
    ttnn.deallocate(x)
    return out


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
            fc1_sharded=FC1_MATMUL,
            fc2_sharded=FC2_MATMUL,
        )

    def forward(self, x, cu_window_seqlens):
        """``x`` is the residual stream, block-sharded; so is the output."""
        attn = self.self_attn(unshard(self.layer_norm1(x)), cu_window_seqlens)
        x = ttnn.add(x, attn, memory_config=x.memory_config())
        ttnn.deallocate(attn)

        mlp = self.mlp(self.layer_norm2(x))
        out = ttnn.add(x, mlp, memory_config=x.memory_config())
        ttnn.deallocate(mlp)
        ttnn.deallocate(x)
        return out
