# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.5 gated full attention (HF ``Qwen3_5Attention``): GQA with QK-norm, partial RoPE and a sigmoid output gate.

Weight layouts that differ from HF are produced by ``safetensors_loader``: q_proj rows are regrouped from HF's
per-head [query | gate] to [all queries | all gates], K and V are fused into ``kv_proj``, and the rotated first
``rotary_dim`` dims of every q/k head (and of q_norm/k_norm) use the interleaved pairs ``ttml.ops.rope`` expects.
"""

from __future__ import annotations

import ttml
from ttml.common.utils import scaled_dot_product_attention_auto
from ttml.models.qwen3.transformer import Qwen3RMSNorm
from ttml.modules import AbstractModuleBase, LinearLayer

from .autograd_ops import autograd_concat, autograd_sigmoid, autograd_split

_INIT = ttml.init.normal(0.0, 0.02)


def _linear(n_in: int, n_out: int) -> LinearLayer:
    return LinearLayer(n_in, n_out, False, weight_init=_INIT)


class Qwen3_5GatedAttention(AbstractModuleBase):
    """Full attention with a sigmoid output gate, QK-norm and partial RoPE (HF Qwen3_5Attention)."""

    def __init__(self, config, layer_idx: int, rope_params) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.rotary_dim = config.rotary_dim
        self.rope_params = rope_params

        q_out = self.num_heads * self.head_dim
        kv_out = self.num_kv_heads * self.head_dim
        # [all queries | all gates]; the loader regroups HF's per-head interleave.
        self.q_proj = _linear(config.hidden_size, 2 * q_out)
        # Fused [K | V], as in the Qwen3 port (grouped_heads_creation splits at the midpoint).
        self.kv_proj = _linear(config.hidden_size, 2 * kv_out)
        self.o_proj = _linear(q_out, config.hidden_size)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def _partial_rope(self, heads, positions):
        if self.rotary_dim == self.head_dim:
            return ttml.ops.rope.rope(heads, self.rope_params, positions)
        rot, rest = autograd_split(heads, [self.rotary_dim, self.head_dim - self.rotary_dim], -1)
        rot = ttml.ops.rope.rope(rot, self.rope_params, positions)
        return autograd_concat([rot, rest], -1)

    def forward(self, hidden_states, mask=None, past_key_values=None, position_offset=0, rope_positions=None):
        q_out = self.num_heads * self.head_dim
        q, gate = autograd_split(self.q_proj(hidden_states), [q_out, q_out], -1)
        kv = self.kv_proj(hidden_states)
        q_heads, k_heads, v_heads = ttml.ops.multi_head_utils.grouped_heads_creation(
            q, kv, self.num_heads, self.num_kv_heads
        )
        q_heads = self.q_norm(q_heads)
        k_heads = self.k_norm(k_heads)

        positions = position_offset if rope_positions is None else rope_positions
        q_heads = self._partial_rope(q_heads, positions)
        k_heads = self._partial_rope(k_heads, positions)

        if past_key_values is not None:
            k_heads, v_heads = past_key_values.update(self.layer_idx, k_heads, v_heads)

        q_seq = q_heads.shape()[2]
        if q_seq == k_heads.shape()[2] and (mask is None or list(mask.shape()) == [1, 1, q_seq, q_seq]):
            # Fused SDPA applies the output gate in its kernels: sdpa * sigmoid(gate), gate per head (B, H, S, D).
            gate = ttml.ops.multi_head_utils.split_heads(gate, self.num_heads)
            attn = ttml.ops.attention.scaled_dot_product_attention(q_heads, k_heads, v_heads, mask, gate=gate)
            return self.o_proj(ttml.ops.multi_head_utils.heads_fusion(attn))
        # Shapes the fused op does not take (per-example masks with batch > 1, a KV cache): composite SDPA, then gate.
        attn = scaled_dot_product_attention_auto(q_heads, k_heads, v_heads, mask)
        attn = ttml.ops.multi_head_utils.heads_fusion(attn)
        attn = ttml.ops.binary.mul(attn, autograd_sigmoid(gate))
        return self.o_proj(attn)
