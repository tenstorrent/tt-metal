# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.5 decoder block: pre-norm gated attention or Gated DeltaNet (by ``config.layer_types``), then a SwiGLU MLP.

The gated attention (HF ``Qwen3_5Attention``) is ``Qwen3Attention`` with ``output_gate``: GQA with QK-norm, RoPE on
the first ``rotary_dim`` channels of each head and a sigmoid output gate.

The zero-centered RMSNorms of Qwen3.5 (HF computes x_hat * (1 + w)) are stored as 1 + w by ``safetensors_loader``,
so the standard ``Qwen3RMSNorm`` applies them.
"""

from __future__ import annotations

import ttml
from ttml.models.qwen3.attention import Qwen3Attention
from ttml.models.qwen3.transformer import Qwen3MLP, Qwen3RMSNorm
from ttml.modules import AbstractModuleBase

from .gated_deltanet import Qwen3_5GatedDeltaNet

__all__ = ["Qwen3_5Block", "Qwen3_5GatedDeltaNet"]


class Qwen3_5Block(AbstractModuleBase):
    """Pre-norm decoder layer holding either gated attention or Gated DeltaNet, then a SwiGLU MLP."""

    def __init__(self, config, layer_idx: int, rope_params) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "full_attention":
            self.self_attn = Qwen3Attention(config, layer_idx, rope_params, output_gate=True)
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
        deltanet_reset=None,
        conv_keep=None,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.layer_type == "full_attention":
            hidden_states = self.self_attn(hidden_states, mask, past_key_values, position_offset, rope_positions)
        else:
            hidden_states = self.linear_attn(
                hidden_states, mask, past_key_values, position_offset, rope_positions, deltanet_reset, conv_keep
            )
        hidden_states = ttml.ops.binary.add(residual, hidden_states)
        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        return ttml.ops.binary.add(residual, hidden_states)
