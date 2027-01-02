# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Qwen3 transformer building blocks.

Provides RMSNorm, SwiGLU MLP, and decoder layer for the Qwen3 architecture.
"""

from __future__ import annotations

from typing import Optional

import ttml
from ttml.modules import AbstractModuleBase, LinearLayer, Parameter

from .attention import Qwen3Attention

# Re-export for callers that import from transformer
__all__ = [
    "Qwen3RMSNorm",
    "Qwen3MLP",
    "Qwen3Block",
]


class Qwen3RMSNorm(AbstractModuleBase):
    """RMSNorm using the fused ``ttml.ops.rmsnorm.rmsnorm`` device op."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.hidden_size = hidden_size
        self.weight = Parameter(ttml.init.ones()((1, 1, 1, hidden_size)))

    def forward(self, hidden_states):
        return ttml.ops.rmsnorm.rmsnorm(hidden_states, self.weight.tensor, self.eps)


class Qwen3MLP(AbstractModuleBase):
    """SwiGLU MLP: gate_proj + up_proj -> silu(gate) * up -> down_proj."""

    # Reads its linear layers' weights directly via ``.weight.tensor`` for fused SwiGLU.
    _fsdp_direct_weight_reads = True

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = LinearLayer(
            hidden_size,
            intermediate_size,
            False,
            weight_init=ttml.init.normal(0.0, 0.02),
        )
        self.up_proj = LinearLayer(
            hidden_size,
            intermediate_size,
            False,
            weight_init=ttml.init.normal(0.0, 0.02),
        )
        self.down_proj = LinearLayer(
            intermediate_size,
            hidden_size,
            False,
            weight_init=ttml.init.normal(0.0, 0.02),
        )

    def forward(self, x):
        projections = (self.gate_proj, self.up_proj, self.down_proj)
        if all(type(p) is LinearLayer and getattr(p, "_fsdp_state", None) is None for p in projections):
            # The fused op reads the weights directly, so it is used only while no projection is wrapped.
            return ttml.ops.swiglu.swiglu(
                x,
                self.gate_proj.weight.tensor,
                self.down_proj.weight.tensor,
                self.up_proj.weight.tensor,
            )
        # A projection is wrapped (a LoRA layer, say): run each one's own forward, or the wrapper would be skipped.
        gate = ttml.ops.unary.silu(self.gate_proj(x))
        return self.down_proj(ttml.ops.binary.mul(gate, self.up_proj(x)))


class Qwen3Block(AbstractModuleBase):
    """Single Qwen3 decoder layer: pre-norm attention + pre-norm MLP."""

    def __init__(self, config, layer_idx: int, rope_params: ttml.ops.rope.RotaryEmbeddingParams) -> None:
        super().__init__()

        self.self_attn = Qwen3Attention(config, layer_idx, rope_params)
        self.mlp = Qwen3MLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states,
        mask: Optional[ttml.autograd.Tensor] = None,
        past_key_values=None,
        position_offset: int = 0,
        rope_positions: Optional[ttml.ops.rope.RotaryEmbeddingPositions] = None,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states,
            mask,
            past_key_values,
            position_offset,
            rope_positions,
        )
        hidden_states = ttml.ops.binary.add(residual, hidden_states)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = ttml.ops.binary.add(residual, hidden_states)
        return hidden_states
