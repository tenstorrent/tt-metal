# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""MiniMax-M3.1's text model: Qwen3's model with M3.1's decoder layers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional

import ttml
from ttml.models.deepseek.moe_sparse_ep import SparseMoEEP
from ttml.models.deepseek.transformer import DeepSeekMLP
from ttml.models.qwen3 import Qwen3
from ttml.models.qwen3.transformer import Qwen3RMSNorm
from ttml.modules import AbstractModuleBase

from .attention import MiniMaxM3Attention


def _moe_config(config) -> SimpleNamespace:
    """The DeepSeek MoE fields of a MiniMax-M3 config: sigmoid scores, the correction bias picks the top-k only, the
    picked scores normalized and scaled by ``routed_scaling_factor``, one expert group, swigluoai in the routed and
    shared experts."""
    return SimpleNamespace(
        dim=config.hidden_size,
        n_routed_experts=config.num_local_experts,
        n_activated_experts=config.num_experts_per_tok,
        n_expert_groups=1,
        n_limited_groups=1,
        score_func="sigmoid",
        route_scale=config.routed_scaling_factor,
        moe_inter_dim=config.intermediate_size,
        n_shared_experts=config.n_shared_experts,
        moe_type="sparse_ep",
        routed_expert_activation="swigluoai",
        shared_expert_activation="swigluoai",
        swiglu_alpha=config.swiglu_alpha,
        swiglu_limit=config.swiglu_limit,
    )


class MiniMaxM3Block(AbstractModuleBase):
    """One MiniMax-M3.1 decoder layer: pre-norm attention and a pre-norm MLP, each added to the residual.

    The MLP is a dense SwiGLU where ``config.moe_layer_freq[layer_idx]`` is 0, otherwise ttml's DeepSeek mixture of
    experts with M3.1's routing (:func:`_moe_config`) and shared expert. Every MLP uses swigluoai, M3.1's clamped
    SwiGLU, with ``config.swiglu_alpha`` and ``config.swiglu_limit``. Under tensor parallelism the dense MLP and the
    shared expert are split across the ``tp`` axis, and the routed experts are divided among its devices.

    Args:
        config: A :class:`~ttml.models.minimax_m3.MiniMaxM3Config`.
        layer_idx: The layer's index, in the model and in ``config.moe_layer_freq``.
        rope_params: As for :class:`~ttml.models.minimax_m3.MiniMaxM3Attention`.

    Raises:
        NotImplementedError: ``config.tp_strategy`` is ``TENSOR_SEQUENCE``: the MLPs take an input replicated across
            the ``tp`` axis, not split along the sequence.
    """

    def __init__(self, config, layer_idx: int, rope_params: ttml.ops.rope.RotaryEmbeddingParams) -> None:
        if config.tp_strategy.sequence_parallel:
            raise NotImplementedError(
                "TENSOR_SEQUENCE: the mixture of experts and the dense MLP take an input replicated across the tp "
                "axis; split along the sequence, the mixture of experts would add up outputs of different tokens"
            )
        super().__init__()
        tp_axis = "tp" if config.tp_strategy.tensor_parallel else None
        self.self_attn = MiniMaxM3Attention(config, layer_idx, rope_params)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if config.moe_layer_freq[layer_idx]:
            self.mlp = SparseMoEEP(_moe_config(config), axis_name=tp_axis)
        else:
            self.mlp = DeepSeekMLP(
                config.hidden_size,
                config.dense_intermediate_size,
                tp_axis_name=tp_axis,
                activation="swigluoai",
                alpha=config.swiglu_alpha,
                limit=config.swiglu_limit,
            )

    def forward(
        self,
        hidden_states,
        mask: Optional[ttml.autograd.Tensor] = None,
        past_key_values=None,
        position_offset: int = 0,
        rope_positions: Optional[ttml.ops.rope.RotaryEmbeddingPositions] = None,
    ):
        residual = hidden_states
        hidden_states = self.self_attn(
            self.input_layernorm(hidden_states), mask, past_key_values, position_offset, rope_positions
        )
        hidden_states = ttml.ops.binary.add(residual, hidden_states)
        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        return ttml.ops.binary.add(residual, hidden_states)


class MiniMaxM3(Qwen3):
    """MiniMax-M3.1's text model: token embedding, :class:`MiniMaxM3Block` layers, final norm and LM head.

    Qwen3's model with M3.1's decoder layers; its RoPE tables rotate ``rotary_dim`` channels of each head.
    :func:`~ttml.models.minimax_m3.load_hf_checkpoint` fills it from a checkpoint.

    Args:
        config: A :class:`~ttml.models.minimax_m3.MiniMaxM3Config`.
        track_memory: As for :class:`~ttml.models.qwen3.Qwen3`.
    """

    def _block(self, config, layer_idx: int, rope_params: ttml.ops.rope.RotaryEmbeddingParams) -> MiniMaxM3Block:
        return MiniMaxM3Block(config, layer_idx, rope_params)
