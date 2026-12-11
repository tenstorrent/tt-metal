# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mistral Large 4 attention oracle: sparse (indexer-selected) latent attention for one layer.

Semantic authority is HF transformers ``modeling_mistral_large4.py`` (``MistralLarge4TextAttention``,
``MistralLarge4TextIndexer``, ``MistralLarge4TextRotaryEmbedding``, ``MistralLarge4TextSoftmaxScaling``).
Each step below performs HF's operations in HF's order; the tests compare the result with the HF
modules themselves.

What differs from HF is only how much is materialized. HF builds a dense ``[heads, queries, keys]``
mask from the top-k indices; here each block of queries attends to the union of its selected keys,
and the indexer scores keys in query blocks. Per query the selected set, the scores and the softmax
are the same, so long caches fit in memory.

Cross-chunk state is explicit: a layer's latent KV and indexer keys are returned and passed back in,
and a KV-sharing layer receives its source layer's latent. Tensors are ``[1, tokens, width]`` for
activations and unbatched for state. Arithmetic runs in the dtype of ``hidden_states`` (float32 or
float64), except the RoPE tables, which are always formed in float32 as HF forms them, so the
float64 oracle is the same model with less rounding noise, not one with different rotations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import rope_dim, runs_indexer, shares_kv

# Memory bounds of the blocked computations; they do not change any result.
_MAX_SCORE_ELEMENTS = 2**28  # elements of one [heads, queries, keys] score block
_MAX_EXPANDED_KEYS = 2**15  # latent keys expanded to per-head keys and values at once


@dataclass(frozen=True)
class KVLatent:
    """Latent KV cache of one layer for positions ``[0, S)``.

    ``k_pass`` is the normalized latent ``[S, kv_lora_rank]``. ``k_rot`` is the shared positional key
    ``[S, rope_dim]`` after rotation, in HF's layout (all first elements of the rotated pairs, then all
    second elements); its width is 0 on a NoPE layer.
    """

    k_pass: torch.Tensor
    k_rot: torch.Tensor

    def __len__(self) -> int:
        return self.k_pass.shape[0]


@dataclass(frozen=True)
class AttentionState:
    """What one layer carries from earlier prefill chunks.

    ``kv`` is None on a KV-sharing layer and ``index_keys`` (``[S, index_head_dim]``) is None on a
    layer that reuses an earlier layer's top-k.
    """

    kv: KVLatent | None
    index_keys: torch.Tensor | None


@dataclass(frozen=True)
class AttentionResult:
    output: torch.Tensor  # [1, tokens, hidden_size]
    state: AttentionState  # covers every position up to the end of this call
    topk: torch.Tensor  # [1, tokens, index_topk] int64 key positions, -1 where fewer keys exist


def rope_frequencies(config, lerope_alpha: torch.Tensor) -> torch.Tensor:
    """Per-pair rotation frequencies ``[qk_rope_head_dim / 2]`` in float32: YaRN times ``exp(alpha)``.

    Evaluated in float32 exactly as HF does, because the rounded values are the model's frequencies:
    a one-ulp change shifts the angle at position 1e6 by up to 0.06 rad.
    """
    dim = config.qk_rope_head_dim
    base = config.rope_theta
    original_max = config.rope_scaling["original_max_position_embeddings"]

    def correction_dim(num_rotations: float) -> float:
        return (dim * math.log(original_max / (num_rotations * 2 * math.pi))) / (2 * math.log(base))

    low = max(math.floor(correction_dim(config.rope_scaling["beta_fast"])), 0)
    high = min(math.ceil(correction_dim(config.rope_scaling["beta_slow"])), dim - 1)
    if low == high:
        high += 0.001
    pos_freqs = base ** (torch.arange(0, dim, 2).to(torch.float32) / dim)
    extrapolation = 1.0 / pos_freqs
    interpolation = 1.0 / (config.rope_scaling["factor"] * pos_freqs)
    ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1)
    extrapolation_factor = 1 - ramp
    inv_freq = interpolation * (1 - extrapolation_factor) + extrapolation * extrapolation_factor
    return inv_freq * lerope_alpha.to(torch.float32).exp()


def rope_cos_sin(frequencies: torch.Tensor, positions: torch.Tensor, dtype: torch.dtype) -> tuple:
    """``cos`` and ``sin`` of ``position * frequency``, ``[tokens, pairs]``, cast to ``dtype``.

    The angle, cos and sin are evaluated in float32 for every ``dtype``, as HF does: near position
    2^20 the float32 angle is rounded by up to 0.03 rad, and that rounding is part of the model.
    """
    angles = positions.to(torch.float32)[:, None] * frequencies
    return angles.cos().to(dtype), angles.sin().to(dtype)


def rotate_interleaved(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the interleaved pairs ``(x0, x1), (x2, x3), ...`` of ``x`` (``[tokens, ..., 2 * pairs]``).

    The output keeps HF's layout: the rotated first elements, then the rotated second elements.
    """
    shape = (x.shape[0],) + (1,) * (x.ndim - 2) + (cos.shape[-1],)
    cos, sin = cos.reshape(shape), sin.reshape(shape)
    first, second = x[..., 0::2], x[..., 1::2]
    return torch.cat([first * cos - second * sin, second * cos + first * sin], dim=-1)


def ssmax_scale(queries: torch.Tensor, positions: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor):
    """Multiply ``queries`` ``[tokens, heads, width]`` by the per-head ``scale * ln(position + 1) + bias``."""
    dtype = queries.dtype
    log_pos = (positions + 1).to(dtype).log()
    factor = scale.to(dtype)[None, :] * log_pos[:, None] + bias.to(dtype)[None, :]
    return queries * factor[:, :, None]


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return weight.to(x.dtype) * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def _index_keys(config, layer, weights, x, cos_sin, previous_keys):
    """The layer's indexer keys ``[S, index_head_dim]`` extended by the tokens ``x``."""
    dtype = x.dtype
    k = x @ weights["indexer.wk.weight"].to(dtype).T
    k = F.layer_norm(
        k,
        (config.index_head_dim,),
        weights["indexer.k_norm.weight"].to(dtype),
        weights["indexer.k_norm.bias"].to(dtype),
        config.index_k_norm_eps,
    )
    rope = rope_dim(config, layer)
    if rope:
        k = torch.cat([rotate_interleaved(k[..., :rope], *cos_sin), k[..., rope:]], dim=-1)
    return k if previous_keys is None else torch.cat([previous_keys, k])


def _index_score_blocks(config, layer, weights, x, positions, cos_sin, keys):
    """The indexer's score of each query in ``x`` against ``keys``, -inf past the query's position, as
    ``(rows, scores [block, keys])`` blocks of queries."""
    dtype = x.dtype
    heads, width = config.index_n_heads, config.index_head_dim

    def w(name: str) -> torch.Tensor:
        return weights[f"indexer.{name}"].to(dtype)

    q = F.layer_norm(
        x, (config.hidden_size,), w("q_input_norm.weight"), w("q_input_norm.bias"), config.index_k_norm_eps
    )
    q = (q @ w("wq_b.weight").T).view(-1, heads, width)
    q = ssmax_scale(q, positions, w("softmax_scaling.scale"), w("softmax_scaling.bias"))
    rope = rope_dim(config, layer)
    if rope:
        q = torch.cat([rotate_interleaved(q[..., :rope], *cos_sin), q[..., rope:]], dim=-1)

    head_weights = (x @ w("weights_proj.weight").T) * heads**-0.5  # [tokens, heads]
    num_keys = keys.shape[0]
    block = max(1, _MAX_SCORE_ELEMENTS // (heads * num_keys))
    key_positions = torch.arange(num_keys)
    keys_t = keys.T
    for begin in range(0, x.shape[0], block):
        rows = slice(begin, begin + block)
        scores = F.relu(torch.matmul(q[rows], keys_t) * width**-0.5)  # [block, heads, keys]
        scores = torch.matmul(head_weights[rows, None, :], scores).squeeze(1)  # [block, keys]
        yield rows, scores.masked_fill(key_positions[None, :] > positions[rows, None], float("-inf"))


def index_scores(config, layer, weights, x, positions, cos_sin, keys) -> torch.Tensor:
    """The indexer's score ``[tokens, keys]`` that ``_select`` ranks (arguments as ``_select``'s), for tests that
    compare scores rather than selections."""
    return torch.cat([scores for _, scores in _index_score_blocks(config, layer, weights, x, positions, cos_sin, keys)])


def _select(config, layer, weights, x, positions, cos_sin, keys):
    """Top-k key positions ``[tokens, index_topk]`` of each query in ``x`` over the causal part of ``keys``."""
    k_select = min(config.index_topk, keys.shape[0])
    topk = torch.full((x.shape[0], config.index_topk), -1, dtype=torch.int64)
    for rows, scores in _index_score_blocks(config, layer, weights, x, positions, cos_sin, keys):
        values, indices = scores.topk(k_select, dim=-1)
        topk[rows, :k_select] = indices.masked_fill(values == float("-inf"), -1)
    return topk


def _own_latent(config, layer, weights, x, cos_sin, previous):
    """The layer's own latent KV extended by the tokens ``x``."""
    compressed = x @ weights["kv_a_proj_with_mqa.weight"].to(x.dtype).T
    k_pass = rms_norm(compressed[:, : config.kv_lora_rank], weights["kv_a_layernorm.weight"], config.rms_norm_eps)
    k_rot = compressed[:, config.kv_lora_rank :]
    if rope_dim(config, layer):
        k_rot = rotate_interleaved(k_rot, *cos_sin)
    if previous is not None:
        k_pass = torch.cat([previous.k_pass, k_pass])
        k_rot = torch.cat([previous.k_rot, k_rot])
    return KVLatent(k_pass, k_rot)


def _check_input(hidden_states, start_pos, state):
    if hidden_states.dtype not in (torch.float32, torch.float64):
        raise ValueError(f"the oracle computes in float32 or float64, got {hidden_states.dtype}")
    if hidden_states.ndim != 3 or hidden_states.shape[0] != 1:
        raise ValueError(f"hidden_states must be [1, tokens, hidden], got {tuple(hidden_states.shape)}")
    if (state is None) != (start_pos == 0):
        raise ValueError("state is required exactly when start_pos > 0")


def _extend_state(config, layer, weights, x, cos_sin, state):
    kv = None
    if not shares_kv(config, layer):
        kv = _own_latent(config, layer, weights, x, cos_sin, None if state is None else state.kv)
    index_keys = None
    if runs_indexer(config, layer):
        index_keys = _index_keys(config, layer, weights, x, cos_sin, None if state is None else state.index_keys)
    return AttentionState(kv=kv, index_keys=index_keys)


def _cos_sin(config, layer, lerope_alpha, positions, dtype):
    if not rope_dim(config, layer):
        return None
    return rope_cos_sin(rope_frequencies(config, lerope_alpha), positions, dtype)


def ml4_attention_state(
    config,
    layer: int,
    weights: dict[str, torch.Tensor],
    hidden_states: torch.Tensor,
    *,
    lerope_alpha: torch.Tensor,
    start_pos: int = 0,
    state: AttentionState | None = None,
) -> AttentionState:
    """The layer's state extended by the tokens at ``[start_pos, start_pos + tokens)``, without attending.

    A position's latent KV and indexer key depend only on the layer's input at that position, so this
    builds the state of a long cache in time linear in its length. The result equals the ``state``
    ``ml4_attention`` returns for the same inputs. Arguments are those of ``ml4_attention``.
    """
    _check_input(hidden_states, start_pos, state)
    x = hidden_states[0]
    positions = torch.arange(start_pos, start_pos + x.shape[0])
    return _extend_state(config, layer, weights, x, _cos_sin(config, layer, lerope_alpha, positions, x.dtype), state)


def _attend(config, layer, queries, latent, topk, kv_b_weight):
    """Per-head softmax attention of each query over its selected keys; returns ``[tokens, heads, v_head_dim]``."""
    heads = config.num_attention_heads
    nope_width = (config.qk_nope_head_dim + config.qk_rope_head_dim) - rope_dim(config, layer)
    scaling = (config.qk_nope_head_dim + config.qk_rope_head_dim) ** -0.5
    tokens, k = topk.shape
    expanded_bound = min(len(latent), _MAX_EXPANDED_KEYS)
    block = min(tokens, max(1, _MAX_SCORE_ELEMENTS // (heads * expanded_bound)))
    if len(latent) > _MAX_EXPANDED_KEYS:
        block = min(block, max(1, _MAX_EXPANDED_KEYS // k))
    output = queries.new_empty(tokens, heads, config.v_head_dim)
    for begin in range(0, tokens, block):
        selected = topk[begin : begin + block]
        valid = selected >= 0
        unique, inverse = torch.unique(selected[valid], return_inverse=True)
        expanded = (latent.k_pass[unique] @ kv_b_weight.T).view(len(unique), heads, nope_width + config.v_head_dim)
        k_nope, values = expanded[..., :nope_width], expanded[..., nope_width:]
        keys = torch.cat([k_nope, latent.k_rot[unique][:, None, :].expand(-1, heads, -1)], dim=-1)
        # [heads, block, unique]
        scores = torch.matmul(queries[begin : begin + block].transpose(0, 1), keys.permute(1, 2, 0)) * scaling
        is_selected = torch.zeros(selected.shape[0], len(unique), dtype=torch.bool)
        is_selected[valid.nonzero(as_tuple=True)[0], inverse] = True
        probabilities = scores.masked_fill(~is_selected, float("-inf")).softmax(dim=-1)
        output[begin : begin + block] = torch.matmul(probabilities, values.transpose(0, 1)).transpose(0, 1)
    return output


def ml4_attention(
    config,
    layer: int,
    weights: dict[str, torch.Tensor],
    hidden_states: torch.Tensor,
    *,
    lerope_alpha: torch.Tensor,
    start_pos: int = 0,
    state: AttentionState | None = None,
    shared_kv: KVLatent | None = None,
    prev_topk: torch.Tensor | None = None,
) -> AttentionResult:
    """Attention of layer ``layer`` for the tokens at positions ``[start_pos, start_pos + tokens)``.

    Args:
        weights: the layer's attention tensors under HF names (``ML4Checkpoint.attention``).
        hidden_states: ``[1, tokens, hidden_size]``, already normalized by the layer's input norm.
        lerope_alpha: the model's learned RoPE frequency log-scale.
        state: the state this function returned for positions ``[0, start_pos)``; None at position 0.
        shared_kv: on a KV-sharing layer, the source layer's latent for ``[0, start_pos + tokens)``.
        prev_topk: on a layer that reuses a top-k, the ``topk`` the nearest earlier indexer layer
            returned for these tokens.
    """
    _check_input(hidden_states, start_pos, state)
    dtype = hidden_states.dtype
    reads_shared_kv, owns_indexer = shares_kv(config, layer), runs_indexer(config, layer)
    if (shared_kv is not None) != reads_shared_kv:
        raise ValueError(f"layer {layer}: shared_kv is required exactly on a KV-sharing layer")
    if (prev_topk is not None) == owns_indexer:
        raise ValueError(f"layer {layer}: prev_topk is required exactly on a layer that reuses a top-k")

    x = hidden_states[0]
    tokens = x.shape[0]
    positions = torch.arange(start_pos, start_pos + tokens)
    heads, rope = config.num_attention_heads, rope_dim(config, layer)
    nope_width = (config.qk_nope_head_dim + config.qk_rope_head_dim) - rope
    cos_sin = _cos_sin(config, layer, lerope_alpha, positions, dtype)
    new_state = _extend_state(config, layer, weights, x, cos_sin, state)

    queries = (x @ weights["q_proj.weight"].to(dtype).T).view(
        tokens, heads, (config.qk_nope_head_dim + config.qk_rope_head_dim)
    )
    q_pass, q_rot = queries[..., :nope_width], queries[..., nope_width:]
    if rope:
        q_rot = rotate_interleaved(q_rot, *cos_sin)
    queries = torch.cat([q_pass, q_rot], dim=-1)
    queries = ssmax_scale(queries, positions, weights["softmax_scaling.scale"], weights["softmax_scaling.bias"])

    latent = shared_kv if reads_shared_kv else new_state.kv
    if len(latent) != start_pos + tokens:
        raise ValueError(f"shared_kv covers {len(latent)} positions, expected {start_pos + tokens}")
    if owns_indexer:
        topk = _select(config, layer, weights, x, positions, cos_sin, new_state.index_keys)
    else:
        topk = prev_topk[0]
        if topk.shape != (tokens, config.index_topk):
            raise ValueError(f"prev_topk must be [1, {tokens}, {config.index_topk}], got {tuple(prev_topk.shape)}")

    attended = _attend(config, layer, queries, latent, topk, weights["kv_b_proj.weight"].to(dtype))
    output = attended.reshape(tokens, heads * config.v_head_dim) @ weights["o_proj.weight"].to(dtype).T
    return AttentionResult(output=output[None], state=new_state, topk=topk[None])
