# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Qwen3 attention with QK-Norm and separate Q/K/V projections.

Key differences from Llama's GroupedQueryAttention:
  - Separate Q, K, V linear projections (not fused KV)
  - QK-Norm: RMSNorm applied per-head on Q and K before RoPE
  - Explicit head_dim that can differ from hidden_size / num_heads
    (e.g. Qwen3-0.6B: hidden=1024, heads=16, head_dim=128)
  - Optional attention bias on all projections
  - Optional sigmoid output gate (``output_gate``, Qwen3.5's gated attention): q_proj also produces a gate per query
    channel, laid out ``[all queries | all gates]``, and the output is sdpa * sigmoid(gate)
"""

from __future__ import annotations

from typing import Optional

import ttml
from ttml.common.utils import scaled_dot_product_attention_auto
from ttml.modules import AbstractModuleBase, LinearLayer, Parameter


class _QKNorm(AbstractModuleBase):
    """RMSNorm for QK normalization (per-head, on head_dim), fused device op."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = Parameter(ttml.init.ones()((1, 1, 1, hidden_size)))

    def forward(self, hidden_states):
        return ttml.ops.rmsnorm.rmsnorm(hidden_states, self.weight.tensor, self.eps)


class Qwen3Attention(AbstractModuleBase):
    def __init__(
        self,
        config,
        layer_idx: int,
        rope_params: ttml.ops.rope.RotaryEmbeddingParams,
        output_gate: bool = False,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.output_gate = output_gate
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.hidden_size = config.hidden_size
        self.rope_params = rope_params

        q_out = self.num_heads * self.head_dim
        kv_out = self.num_kv_heads * self.head_dim

        self.q_proj = LinearLayer(
            self.hidden_size,
            2 * q_out if output_gate else q_out,
            config.attention_bias,
            weight_init=ttml.init.normal(0.0, 0.02),
            bias_init=ttml.init.zeros(),
        )
        # Fused KV projection (Llama-style): a single [hidden -> 2*kv_out] matmul
        # produces the [K | V] tensor that grouped_heads_creation consumes directly. Layout is K features
        # first, V features second (grouped_heads_creation / nlp_create_qkv_heads
        # splits the last dim at the midpoint into K then V). The HF loader builds
        # this fused weight by concatenating k_proj (K rows) and v_proj (V rows).
        self.kv_proj = LinearLayer(
            self.hidden_size,
            2 * kv_out,
            config.attention_bias,
            weight_init=ttml.init.normal(0.0, 0.02),
            bias_init=ttml.init.zeros(),
        )
        self.o_proj = LinearLayer(
            q_out,
            self.hidden_size,
            config.attention_bias,
            weight_init=ttml.init.normal(0.0, 0.02),
            bias_init=ttml.init.zeros(),
        )

        self.q_norm = _QKNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = _QKNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states,
        attention_mask: Optional[ttml.autograd.Tensor] = None,
        past_key_values=None,
        position_offset: int = 0,
        rope_positions: Optional[ttml.ops.rope.RotaryEmbeddingPositions] = None,
    ):
        q = self.q_proj(hidden_states)
        gate = None
        if self.output_gate:
            q_out = self.num_heads * self.head_dim
            gate = ttml.ops.multi_head_utils.split_heads(ttml.ops.reshape.slice(q, 3, q_out, 2 * q_out), self.num_heads)
            q = ttml.ops.reshape.slice(q, 3, 0, q_out)
        # Single fused KV matmul produces the [K | V] tensor directly
        kvs = self.kv_proj(hidden_states)

        query_heads, key_heads, value_heads = ttml.ops.multi_head_utils.grouped_heads_creation(
            q,
            kvs,
            self.num_heads,
            self.num_kv_heads,
        )

        # Per-head QK-Norm, before RoPE (matches HF Qwen3 ordering). V is left unnormed.
        query_heads = self.q_norm(query_heads)
        key_heads = self.k_norm(key_heads)

        positions = position_offset if rope_positions is None else rope_positions
        query_heads = ttml.ops.rope.rope(query_heads, self.rope_params, positions)
        key_heads = ttml.ops.rope.rope(key_heads, self.rope_params, positions)

        if past_key_values is not None:
            key_heads, value_heads = past_key_values.update(self.layer_idx, key_heads, value_heads)

        attn = scaled_dot_product_attention_auto(query_heads, key_heads, value_heads, attention_mask, gate)

        attn_output = ttml.ops.multi_head_utils.heads_fusion(attn)
        return self.o_proj(attn_output)
