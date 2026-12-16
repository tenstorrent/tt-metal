# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.experimental.alpamayo2_edge.common.config import TextConfig
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.model_config import Precision
from models.experimental.alpamayo2_edge.tt.expert.attention import TtExpertAttention
from models.experimental.alpamayo2_edge.tt.expert.mlp import TtExpertMLP
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.expert.rmsnorm import TtExpertRMSNorm


class TtExpertDecoderLayer(LightweightModule):
    """Pre-norm attention over the language model's cache and an MLP, each added into the action tokens."""

    def __init__(self, device, config: TextConfig, precision: Precision, state_dict, prefix):
        super().__init__()
        self.input_layernorm = TtExpertRMSNorm(device, config, state_dict, f"{prefix}input_layernorm.")
        self.self_attn = TtExpertAttention(device, config, precision, state_dict, f"{prefix}self_attn.")
        self.post_attention_layernorm = TtExpertRMSNorm(
            device, config, state_dict, f"{prefix}post_attention_layernorm."
        )
        self.mlp = TtExpertMLP(device, config, precision, state_dict, f"{prefix}mlp.")

    def forward(self, x, cos, sin, mask, cache: TtLayerKVCache):
        """Returns ``x`` holding the layer's output."""
        normed = self.input_layernorm(x)
        attn = self.self_attn(normed, cos, sin, mask, cache)
        ttnn.deallocate(normed)
        ttnn.add_(x, attn)
        ttnn.deallocate(attn)
        normed = self.post_attention_layernorm(x)
        mlp = self.mlp(normed)
        ttnn.deallocate(normed)
        ttnn.add_(x, mlp)
        ttnn.deallocate(mlp)
        return x
