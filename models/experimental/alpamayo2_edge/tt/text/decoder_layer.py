# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.experimental.alpamayo2_edge.common.config import TextConfig
from models.experimental.alpamayo2_edge.tt.model_config import Precision
from models.common.lightweightmodule import LightweightModule
from models.experimental.alpamayo2_edge.tt.text.attention import TtTextAttention
from models.experimental.alpamayo2_edge.tt.text.kv_cache import TtLayerKVCache
from models.experimental.alpamayo2_edge.tt.text.mlp import TtTextMLP
from models.experimental.alpamayo2_edge.tt.text.model_config import (
    PREFILL_MEMORY_CONFIG,
    decode_norm_kwargs,
)
from models.experimental.alpamayo2_edge.tt.text.rmsnorm import TtTextRMSNorm
from models.experimental.alpamayo2_edge.tt.text.prefill import PrefillChunk


class TtTextDecoderLayer(LightweightModule):
    """Pre-norm attention and MLP, each added to the residual stream.

    The residual stream is the layer's input ``x``: both adds write into it, so no second copy of
    the stream is live while the MLP's intermediate is.
    """

    def __init__(self, device, config: TextConfig, precision: Precision, state_dict, prefix):
        super().__init__()
        self.input_layernorm = TtTextRMSNorm(device, config, state_dict, f"{prefix}input_layernorm.")
        self.self_attn = TtTextAttention(device, config, precision, state_dict, f"{prefix}self_attn.")
        self.post_attention_layernorm = TtTextRMSNorm(device, config, state_dict, f"{prefix}post_attention_layernorm.")
        self.mlp = TtTextMLP(device, config, precision, state_dict, f"{prefix}mlp.")
        self.prefill_norm = {"memory_config": PREFILL_MEMORY_CONFIG}
        self.decode_norm = decode_norm_kwargs(device, config.hidden)

    def _residual(self, x, attn, norm, mlp_forward):
        ttnn.add_(x, attn)
        ttnn.deallocate(attn)
        normed = self.post_attention_layernorm(x, **norm)
        mlp = mlp_forward(normed)  # frees normed
        ttnn.add_(x, mlp)
        ttnn.deallocate(mlp)
        return x

    def forward_prefill(self, x, chunk: PrefillChunk, cache: TtLayerKVCache):
        """One prefill chunk ``x`` ``[1, 1, chunk.rows, hidden]``; returns ``x`` holding the layer's output."""
        normed = self.input_layernorm(x, **self.prefill_norm)
        attn = self.self_attn.forward_prefill(normed, chunk, cache)
        ttnn.deallocate(normed)
        return self._residual(x, attn, self.prefill_norm, self.mlp.forward_prefill)

    def forward_decode(self, x, cos, sin, trans_mat, cache_index, cache: TtLayerKVCache):
        """``x`` is the residual stream, sharded as ``decode_residual_memory_config``; returns ``x`` holding
        the layer's output."""
        normed = self.input_layernorm(x, **self.decode_norm)
        attn = self.self_attn.forward_decode(normed, cos, sin, trans_mat, cache_index, cache)
        ttnn.deallocate(normed)
        return self._residual(x, attn, self.decode_norm, self.mlp.forward_decode)
