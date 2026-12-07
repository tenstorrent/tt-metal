# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mistral Large 4 decoder layer and layer-streamed stack oracles.

A decoder layer is HF's ``MistralLarge4TextDecoderLayer``: pre-norm attention with a residual, then
pre-norm feed-forward (dense on the first layer, MoE after it) with a residual. The stack runs the
layers in order over a run of tokens, asking for each layer's weights only when it reaches the
layer, so one layer's weights are resident at a time.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from models.demos.deepseek_v3_d_p.reference.mistral_large_4.attention import (
    AttentionState,
    KVLatent,
    ml4_attention,
    ml4_attention_state,
    rms_norm,
)
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.config import ML4Dims
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.ffn import ml4_dense_ffn, ml4_moe


@dataclass(frozen=True)
class LayerResult:
    output: torch.Tensor  # [1, tokens, hidden_size]
    state: AttentionState  # the layer's latent KV and indexer keys up to the end of this call
    topk: torch.Tensor  # [1, tokens, index_topk] key positions the layer attended through


def ml4_decoder_layer(
    dims: ML4Dims,
    layer: int,
    weights: dict,
    hidden_states: torch.Tensor,
    *,
    lerope_alpha: torch.Tensor,
    start_pos: int = 0,
    state: AttentionState | None = None,
    shared_kv: KVLatent | None = None,
    prev_topk: torch.Tensor | None = None,
) -> LayerResult:
    """One decoder layer for the tokens at positions ``[start_pos, start_pos + tokens)``.

    ``weights`` is ``ML4Checkpoint.layer(layer)``: ``input_layernorm``, ``post_attention_layernorm``,
    ``attention`` and ``ffn`` (dense layer) or ``moe``. ``hidden_states`` is the layer input
    ``[1, tokens, hidden_size]``. The remaining arguments are those of ``ml4_attention``.
    """
    if dims.is_moe[layer] != ("moe" in weights):
        raise ValueError(f"layer {layer}: feed-forward weights do not match the layer's type")
    attention = ml4_attention(
        dims,
        layer,
        weights["attention"],
        rms_norm(hidden_states, weights["input_layernorm"], dims.rms_norm_eps),
        lerope_alpha=lerope_alpha,
        start_pos=start_pos,
        state=state,
        shared_kv=shared_kv,
        prev_topk=prev_topk,
    )
    hidden_states = hidden_states + attention.output
    normalized = rms_norm(hidden_states, weights["post_attention_layernorm"], dims.rms_norm_eps)
    if dims.is_moe[layer]:
        feed_forward = ml4_moe(dims, weights["moe"], normalized)
    else:
        feed_forward = ml4_dense_ffn(weights["ffn"], normalized)
    return LayerResult(output=hidden_states + feed_forward, state=attention.state, topk=attention.topk)


def ml4_decoder_layer_state(
    dims: ML4Dims,
    layer: int,
    weights: dict,
    hidden_states: torch.Tensor,
    *,
    lerope_alpha: torch.Tensor,
    start_pos: int = 0,
    state: AttentionState | None = None,
) -> AttentionState:
    """The layer's state extended by the layer inputs ``hidden_states``, without running the layer.

    Equals the ``state`` ``ml4_decoder_layer`` returns for the same inputs, in time linear in the
    number of tokens: the way to prepare a long cache for a chunk that is then run in full.
    """
    return ml4_attention_state(
        dims,
        layer,
        weights["attention"],
        rms_norm(hidden_states, weights["input_layernorm"], dims.rms_norm_eps),
        lerope_alpha=lerope_alpha,
        start_pos=start_pos,
        state=state,
    )


def ml4_layer_streamed_forward(
    dims: ML4Dims,
    layer_weights: Callable[[int], dict],
    hidden_states: torch.Tensor,
    *,
    lerope_alpha: torch.Tensor,
    num_layers: int | None = None,
    states: list[AttentionState] | None = None,
    on_layer: Callable[[int, LayerResult], None] | None = None,
) -> tuple[torch.Tensor, list[AttentionState]]:
    """Run layers ``0 .. num_layers - 1`` over the next tokens of one sequence.

    Args:
        layer_weights: returns ``ML4Checkpoint.layer(i)`` for layer ``i``; called once per layer, and
            the result is dropped before the next layer is requested.
        hidden_states: the token embeddings ``[1, tokens, hidden_size]`` of the next tokens.
        num_layers: how many leading layers to run; all of them by default.
        states: the per-layer states this function returned for the tokens before these; None when
            the tokens start at position 0.
        on_layer: called with each layer's index and result, for callers that keep per-layer outputs.

    Returns the last run layer's output, before the final norm, and the per-layer states that now
    cover these tokens as well. The states hold every layer's latent KV and indexer keys, about
    2.8 kB per token and layer in float32 at the real dimensions.
    """
    num_layers = dims.num_layers if num_layers is None else num_layers
    if states is not None and len(states) != num_layers:
        raise ValueError(f"states cover {len(states)} layers, expected {num_layers}")
    # Layer 0 always owns its latent KV, so its length is the number of tokens already run.
    start_pos = 0 if states is None else len(states[0].kv)
    new_states: list[AttentionState] = []
    topk = None
    for layer in range(num_layers):
        source = dims.kv_source_layers[layer]
        result = ml4_decoder_layer(
            dims,
            layer,
            layer_weights(layer),
            hidden_states,
            lerope_alpha=lerope_alpha,
            start_pos=start_pos,
            state=None if states is None else states[layer],
            shared_kv=new_states[source].kv if source != layer else None,
            prev_topk=None if dims.runs_indexer[layer] else topk,
        )
        hidden_states, topk = result.output, result.topk
        new_states.append(result.state)
        if on_layer is not None:
            on_layer(layer, result)
    return hidden_states, new_states
