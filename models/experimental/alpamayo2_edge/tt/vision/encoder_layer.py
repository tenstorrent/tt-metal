# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.experimental.alpamayo2_edge.common.config import VisionConfig
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import Precision
from models.experimental.alpamayo2_edge.tt.vision.attention import TtVisionAttention
from models.experimental.alpamayo2_edge.tt.vision.layernorm import TtVisionLayerNorm
from models.experimental.alpamayo2_edge.tt.vision.mlp import TtVisionMLP


class TtVisionEncoderLayer(LightweightModule):
    """Pre-LN encoder layer: x + attn(ln1(x)), then + mlp(ln2(.))."""

    def __init__(self, device, config: VisionConfig, precision: Precision, state_dict, prefix):
        super().__init__()
        self.layer_norm1 = TtVisionLayerNorm(device, config, precision, state_dict, f"{prefix}layer_norm1.")
        self.self_attn = TtVisionAttention(device, config, precision, state_dict, f"{prefix}self_attn.")
        self.layer_norm2 = TtVisionLayerNorm(device, config, precision, state_dict, f"{prefix}layer_norm2.")
        self.mlp = TtVisionMLP(device, config, precision, state_dict, f"{prefix}mlp.")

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
