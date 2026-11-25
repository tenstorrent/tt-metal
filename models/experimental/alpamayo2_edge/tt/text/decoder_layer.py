# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.text.attention import TtTextAttention
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.mlp import TtTextMLP
from models.experimental.alpamayo2_edge.tt.text.model_config import DECODE_MEMORY_CONFIG, PREFILL_MEMORY_CONFIG
from models.experimental.alpamayo2_edge.tt.text.rmsnorm import TtTextRMSNorm
from models.experimental.alpamayo2_edge.tt.text.prefill import PrefillChunk


class TtTextDecoderLayer(LightweightModule):
    """Pre-norm attention and MLP, each added to the residual stream."""

    def __init__(self, device, config, state_dict, prefix):
        super().__init__()
        self.input_layernorm = TtTextRMSNorm(device, config, state_dict, f"{prefix}input_layernorm.")
        self.self_attn = TtTextAttention(device, config, state_dict, f"{prefix}self_attn.")
        self.post_attention_layernorm = TtTextRMSNorm(device, config, state_dict, f"{prefix}post_attention_layernorm.")
        self.mlp = TtTextMLP(device, config, state_dict, f"{prefix}mlp.")

    def _residual(self, x, attn, memory_config, mlp_forward):
        h = ttnn.add(x, attn, memory_config=memory_config)
        ttnn.deallocate(attn)
        normed = self.post_attention_layernorm(h, memory_config)
        mlp = mlp_forward(normed)
        ttnn.deallocate(normed)
        out = ttnn.add(h, mlp, memory_config=memory_config)
        ttnn.deallocate(h)
        ttnn.deallocate(mlp)
        return out

    def forward_prefill(self, x, chunk: PrefillChunk, cache: TtLayerKVCache):
        """One prefill chunk ``x`` ``[1, 1, chunk.rows, hidden]``; does not consume ``x``."""
        normed = self.input_layernorm(x, PREFILL_MEMORY_CONFIG)
        attn = self.self_attn.forward_prefill(normed, chunk, cache)
        ttnn.deallocate(normed)
        return self._residual(x, attn, PREFILL_MEMORY_CONFIG, self.mlp.forward_prefill)

    def forward_decode(self, x, cos, sin, cache_index, cache: TtLayerKVCache):
        """Does not consume ``x``."""
        normed = self.input_layernorm(x, DECODE_MEMORY_CONFIG)
        attn = self.self_attn.forward_decode(normed, cos, sin, cache_index, cache)
        ttnn.deallocate(normed)
        return self._residual(x, attn, DECODE_MEMORY_CONFIG, self.mlp.forward_decode)
