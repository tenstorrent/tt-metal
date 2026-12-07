# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.5 decoder layers: gated attention, Gated DeltaNet, and the block that holds one of them.

Layouts follow the rest of ttml: hidden states are [B, 1, T, D] bf16 TILE.

Weight layout differences from HF are applied by the loader (``loader.py``), not here:
  * zero-centered RMSNorm weights (HF computes x_hat * (1 + w)) are stored as 1 + w, so the
    standard ``ttml.ops.rmsnorm.rmsnorm`` applies them;
  * q_proj rows are regrouped from HF's per-head [query | gate] to [all queries | all gates];
  * the rotated first ``rotary_dim`` dims of every q/k head (and of q_norm/k_norm) are permuted
    from HF's half-split RoPE layout to the interleaved pairs ``ttml.ops.rope`` expects.
"""

from __future__ import annotations

import ttml
import ttnn
from ttml.common.utils import scaled_dot_product_attention_auto
from ttml.models.qwen3.transformer import Qwen3MLP, Qwen3RMSNorm
from ttml.modules import AbstractModuleBase, LinearLayer, Parameter

from .ops import (
    autograd_concat,
    autograd_sigmoid,
    autograd_split,
    deltanet_decay,
    l2norm_last_dim,
    mask_rows,
    sigmoid_fp32,
)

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

        attn = scaled_dot_product_attention_auto(q_heads, k_heads, v_heads, mask)
        attn = ttml.ops.multi_head_utils.heads_fusion(attn)
        attn = ttml.ops.binary.mul(attn, autograd_sigmoid(gate))
        return self.o_proj(attn)


class Qwen3_5GatedDeltaNet(AbstractModuleBase):
    """Gated DeltaNet linear attention (HF Qwen3_5GatedDeltaNet), training path only (no cache)."""

    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.eps = config.rms_norm_eps
        if config.linear_conv_kernel_dim != 4:
            raise ValueError("ttml's qkv_causal_conv1d_silu supports a 4-tap kernel only")
        conv_dim = 2 * self.key_dim + self.value_dim
        h = config.hidden_size

        self.in_proj_qkv = _linear(h, conv_dim)
        self.in_proj_z = _linear(h, self.value_dim)
        self.in_proj_b = _linear(h, self.num_v_heads)
        self.in_proj_a = _linear(h, self.num_v_heads)
        self.out_proj = _linear(self.value_dim, h)
        # Depthwise conv taps: tap_j multiplies x[t - 3 + j] (= HF conv1d.weight[:, 0, j]).
        self.conv_tap0 = Parameter(ttml.init.zeros()((1, 1, 1, conv_dim)))
        self.conv_tap1 = Parameter(ttml.init.zeros()((1, 1, 1, conv_dim)))
        self.conv_tap2 = Parameter(ttml.init.zeros()((1, 1, 1, conv_dim)))
        self.conv_tap3 = Parameter(ttml.init.ones()((1, 1, 1, conv_dim)))
        self.A_log = Parameter(ttml.init.zeros()((1, 1, 1, self.num_v_heads)))
        self.dt_bias = Parameter(ttml.init.ones()((1, 1, 1, self.num_v_heads)))
        # Per-head gated RMSNorm over head_v_dim (plain weight, not zero-centered).
        self.norm_weight = Parameter(ttml.init.ones()((1, 1, 1, self.head_v_dim)))
        self._history = None
        # Optional [B, 1, T, HV] fp32 tensor added to the decay gate g: a large negative value at a packed
        # segment's first token resets the recurrent state there (see packing.py). Set via Qwen3_5.set_sequence_resets.
        self.sequence_reset = None
        self.conv_keep = None  # optional [B, 1, T, 1]: 0 at packed filler tokens, else 1

    def _zero_history(self, like):
        if self._history is None:
            conv_dim = 2 * self.key_dim + self.value_dim
            self._history = ttnn.zeros(
                [1, 1, 3, conv_dim], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=like.get_value().device()
            )
        return self._history

    def _l2norm_heads(self, x, num_heads):
        b, _, t, _ = x.shape()
        x = ttml.ops.reshape.reshape(x, [b, t, num_heads, self.head_k_dim])
        x = l2norm_last_dim(x, 1e-6)
        return ttml.ops.reshape.reshape(x, [b, 1, t, num_heads * self.head_k_dim])

    def forward(self, hidden_states, mask=None, past_key_values=None, position_offset=0, rope_positions=None):
        if past_key_values is not None:
            raise NotImplementedError("Qwen3_5GatedDeltaNet has no KV/state cache yet (training only)")
        if hidden_states.shape()[0] != 1:
            raise ValueError("qkv_causal_conv1d_silu takes one sequence per device; use micro-batch 1")

        qkv = self.in_proj_qkv(hidden_states)
        if self.conv_keep is not None:  # packed: zero the filler tokens so each example's conv starts from zeros
            qkv = mask_rows(qkv, self.conv_keep.get_value())
        z = self.in_proj_z(hidden_states)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        q, k, v = ttml.ops.conv.qkv_causal_conv1d_silu(
            qkv,
            self._zero_history(hidden_states),
            self.conv_tap0.tensor,
            self.conv_tap1.tensor,
            self.conv_tap2.tensor,
            self.conv_tap3.tensor,
            self.key_dim,
            self.key_dim,
            self.value_dim,
        )
        q = self._l2norm_heads(q, self.num_k_heads)
        k = self._l2norm_heads(k, self.num_k_heads)
        beta = sigmoid_fp32(b)
        reset = None if self.sequence_reset is None else self.sequence_reset.get_value()
        g = deltanet_decay(a, self.A_log.tensor, self.dt_bias.tensor, reset)

        # Head-major output [B*HV, 1, T, V]; the op repeats each k head HV/HK times (HF repeat_interleave).
        core = ttml.ops.chunk_gated_delta_rule.chunk_gated_delta_rule(
            q, k, v, g, beta, self.head_k_dim, 64, self.head_k_dim**-0.5
        )
        core = ttml.ops.rmsnorm.gated_rmsnorm(core, z, self.norm_weight.tensor, self.eps)
        return self.out_proj(core)


class Qwen3_5Block(AbstractModuleBase):
    """Pre-norm decoder layer holding either gated attention or Gated DeltaNet, then a SwiGLU MLP."""

    def __init__(self, config, layer_idx: int, rope_params) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "full_attention":
            self.self_attn = Qwen3_5GatedAttention(config, layer_idx, rope_params)
        elif self.layer_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(config, layer_idx)
        else:
            raise ValueError(f"unknown layer type {self.layer_type!r}")
        self.mlp = Qwen3MLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states,
        mask: ttml.autograd.Tensor | None = None,
        past_key_values=None,
        position_offset: int = 0,
        rope_positions=None,
    ):
        mixer = self.self_attn if self.layer_type == "full_attention" else self.linear_attn
        residual = hidden_states
        hidden_states = mixer(
            self.input_layernorm(hidden_states), mask, past_key_values, position_offset, rope_positions
        )
        hidden_states = ttml.ops.binary.add(residual, hidden_states)
        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        return ttml.ops.binary.add(residual, hidden_states)
