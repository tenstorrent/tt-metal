# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Pure-torch CPU semantics of the Qwen4-35B-A3B (``qwen4_moe``) building blocks. No ttnn, no transformers import.

Generalized from ``qwen38_flash_next/reference.py``: nothing here knows a model size; every dimension comes in as an
argument (callers read it from ``config.py``). Cross-read against ``modeling_qwen4_moe.py`` of transformers main
(see RESULT.md for the places where the two disagree or where a convention is still open).

Precision contract (reference): FP32 for GDN state, decay, l2norm, every RMS statistic, router softmax and the
attention softmax; activations stay in the caller's dtype.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F


# ------------------------------------------------------------------------------------------------ norms
def zero_centered_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, group_size: int | None = None
) -> torch.Tensor:
    """HF ``Qwen4MoeTextRMSNorm``: FP32 statistics, learned ``1 + weight`` scale, optional per-group statistics."""

    x_float = x.float()
    if group_size is None:
        normalized = x_float * torch.rsqrt(x_float.square().mean(dim=-1, keepdim=True) + eps)
    else:
        if x.shape[-1] % group_size:
            raise ValueError(f"last dimension {x.shape[-1]} is not divisible by group_size={group_size}")
        grouped = x_float.unflatten(-1, (x.shape[-1] // group_size, group_size))
        normalized = (grouped * torch.rsqrt(grouped.square().mean(dim=-1, keepdim=True) + eps)).flatten(-2)
    if weight.shape != (x.shape[-1],):
        raise ValueError(f"norm weight shape {tuple(weight.shape)} does not match width {x.shape[-1]}")
    return (normalized * (1.0 + weight.float())).to(x.dtype)


def gated_rms_norm(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float, activation: Literal["sigmoid", "silu"]
) -> torch.Tensor:
    """HF ``Qwen4MoeTextRMSNormGated`` (GDN output norm): ``w * rms(x) * act(gate)``, plain ``w`` (no ``1 +``)."""

    dtype = x.dtype
    x_float = x.float()
    normalized = (x_float * torch.rsqrt(x_float.square().mean(dim=-1, keepdim=True) + eps)).to(dtype)
    act = torch.sigmoid if activation == "sigmoid" else F.silu
    return ((weight * normalized) * act(gate.float())).to(dtype)


# ------------------------------------------------------------------------------------------------ hyper-connections
def gated_residual_read(
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read one H-wide block input from the ``hc_count``-stream residual. Returns (block_input, normalized streams)."""

    expected_width = hc_count * hidden_size
    if residual.shape[-1] != expected_width:
        raise ValueError(f"expected residual width {expected_width}, got {residual.shape[-1]}")
    normalized = zero_centered_rms_norm(residual, norm_weight, eps, group_size=hidden_size)
    low_rank = F.silu(F.linear(normalized, down_weight) / hc_count)
    gate = torch.sigmoid(F.linear(low_rank, up_weight)).unflatten(-1, (hc_count, hidden_size))
    block_input = (gate * normalized.unflatten(-1, (hc_count, hidden_size))).mean(dim=-2)
    return block_input, normalized


def gated_residual_injection(normalized: torch.Tensor, inject_weight: torch.Tensor, hc_count: int) -> torch.Tensor:
    """Per-stream write coefficients ``2 * sigmoid(inject(normalized) / hc_count)`` -> ``[..., hc_count]``."""

    return 2 * torch.sigmoid(F.linear(normalized, inject_weight) / hc_count)


def gated_residual_write(
    block_output: torch.Tensor, residual: torch.Tensor, injection: torch.Tensor, hc_count: int, hidden_size: int
) -> torch.Tensor:
    """``residual[k] += injection[k] * block_output`` for every stream k (the residual is the UN-normalized one)."""

    if residual.shape[-1] != hc_count * hidden_size or injection.shape != (*residual.shape[:-1], hc_count):
        raise ValueError("residual / injection do not have the hyper-connection shape")
    if block_output.shape[:-1] != residual.shape[:-1] or block_output.shape[-1] != hidden_size:
        raise ValueError("block output is not aligned with the residual batch and hidden size")
    branches = residual.unflatten(-1, (hc_count, hidden_size))
    return (branches + injection.unsqueeze(-1) * block_output.unsqueeze(-2)).flatten(-2)


# ------------------------------------------------------------------------------------------------ MTP input fusion
def mtp_input_fusion(
    input_embedding: torch.Tensor,
    hidden_state: torch.Tensor,
    embedding_norm_weight: torch.Tensor,
    hidden_norm_weight: torch.Tensor,
    fc_embedding_weight: torch.Tensor,
    fc_hidden_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    eps: float,
    *,
    hidden_norm: Literal["stream", "global"],
) -> torch.Tensor:
    """MTP input mixing for the ``hc_count``-stream state.

    ``fc_hidden`` is shared by the stream views and the projected token embedding is added to every stream.
    ``hidden_norm`` selects the granularity of ``pre_fc_norm_hidden`` and is deliberately REQUIRED: HF
    ``MtpLayerHC`` normalizes per stream (``group_size=H``, "stream"), SGLang and the qwen38 oracle use one RMS over
    the whole ``hc_count * H`` vector ("global"). The checkpoint cannot tell them apart (same weight shape); only MTP
    draft acceptance depends on it. Open convention: see RESULT.md.
    """

    if hidden_norm not in ("stream", "global"):
        raise ValueError(f"hidden_norm must be 'stream' or 'global', got {hidden_norm!r}")
    if input_embedding.shape[:-1] != hidden_state.shape[:-1]:
        raise ValueError("embedding and hidden state prefixes differ")
    if input_embedding.shape[-1] != hidden_size or hidden_state.shape[-1] != hc_count * hidden_size:
        raise ValueError("MTP input widths do not match hidden_size/hc_count")
    embedding = F.linear(zero_centered_rms_norm(input_embedding, embedding_norm_weight, eps), fc_embedding_weight)
    hidden = zero_centered_rms_norm(
        hidden_state, hidden_norm_weight, eps, group_size=hidden_size if hidden_norm == "stream" else None
    )
    hidden = F.linear(hidden.unflatten(-1, (hc_count, hidden_size)), fc_hidden_weight)
    return (hidden + embedding.unsqueeze(-2)).flatten(-2)


# ------------------------------------------------------------------------------------------------ MoE router
def router_topk(logits: torch.Tensor, top_k: int, normalize: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 softmax, top-k, optional renormalization of the selected scores (``norm_topk_prob``)."""

    if not 0 < top_k <= logits.shape[-1]:
        raise ValueError(f"top_k={top_k} is outside [1, {logits.shape[-1]}]")
    scores, indices = torch.topk(torch.softmax(logits.float(), dim=-1), top_k, dim=-1)
    if normalize:
        scores = scores / scores.sum(dim=-1, keepdim=True)
    return scores.to(logits.dtype), indices


# ------------------------------------------------------------------------------------------------ gated delta rule
def _l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def gated_delta_recurrent(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    *,
    l2_normalize_qk: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Serial FP32 gated delta rule: the decode step (sequence 1) and the exact prefill oracle.

    query/key ``[B,S,Hv,Dk]`` (already repeated to the value heads), value ``[B,S,Hv,Dv]``, log_decay/beta
    ``[B,S,Hv]``, state ``[B,Hv,Dk,Dv]``. Returns (output ``[B,S,Hv,Dv]`` in the input dtype, final FP32 state).
    """

    if query.shape != key.shape or query.shape[:-1] != value.shape[:-1]:
        raise ValueError("query, key, and value shapes are incompatible")
    if log_decay.shape != query.shape[:-1] or beta.shape != query.shape[:-1]:
        raise ValueError("decay/beta shapes must be [batch, sequence, heads]")
    input_dtype = query.dtype
    if l2_normalize_qk:
        query, key = _l2_norm(query.float()), _l2_norm(key.float())
    query, key, value, beta, log_decay = [
        t.transpose(1, 2).contiguous().float() for t in (query, key, value, beta, log_decay)
    ]
    batch, heads, sequence, key_dim = key.shape
    query = query * (1.0 / math.sqrt(key_dim))
    state = (
        torch.zeros(batch, heads, key_dim, value.shape[-1], dtype=torch.float32, device=value.device)
        if initial_state is None
        else initial_state.to(device=value.device, dtype=torch.float32)
    )
    output = torch.empty(batch, heads, sequence, value.shape[-1], dtype=torch.float32, device=value.device)
    for t in range(sequence):
        state = state * log_decay[:, :, t].exp()[..., None, None]
        remembered = (state * key[:, :, t].unsqueeze(-1)).sum(dim=-2)
        delta = (value[:, :, t] - remembered) * beta[:, :, t].unsqueeze(-1)
        state = state + key[:, :, t].unsqueeze(-1) * delta.unsqueeze(-2)
        output[:, :, t] = (state * query[:, :, t].unsqueeze(-1)).sum(dim=-2)
    return output.transpose(1, 2).contiguous().to(input_dtype), state


def gated_delta_chunked(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    *,
    chunk_size: int = 64,
    l2_normalize_qk: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked (UT-transform) form of the same recurrence: the prefill algorithm of HF ``torch_chunk_gated_delta_rule``.

    Same arguments and results as :func:`gated_delta_recurrent`; mathematically identical, numerically different
    (matmuls over chunks instead of a token loop). ``chunk_size`` must be positive; the tail chunk is zero padded.
    """

    if query.shape != key.shape or query.shape[:-1] != value.shape[:-1] or chunk_size <= 0:
        raise ValueError("query, key, and value shapes are incompatible")
    input_dtype = query.dtype
    if l2_normalize_qk:
        query, key = _l2_norm(query.float()), _l2_norm(key.float())
    query, key, value, beta, decay = [
        t.transpose(1, 2).contiguous().float() for t in (query, key, value, beta, log_decay)
    ]
    batch, heads, sequence, key_dim = key.shape
    value_dim = value.shape[-1]
    query = query * (1.0 / math.sqrt(key_dim))
    pad = (-sequence) % chunk_size
    query, key, value = (F.pad(t, (0, 0, 0, pad)) for t in (query, key, value))
    beta, decay = (F.pad(t, (0, pad)) for t in (beta, decay))  # zero decay/beta on padding: the state passes through
    chunks = (sequence + pad) // chunk_size
    v_beta, k_beta = value * beta.unsqueeze(-1), key * beta.unsqueeze(-1)
    query, key, k_beta, v_beta = (t.reshape(batch, heads, chunks, chunk_size, -1) for t in (query, key, k_beta, v_beta))
    decay = decay.reshape(batch, heads, chunks, chunk_size)

    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    cum = decay.cumsum(dim=-1)  # log of the decay product from the chunk start to position t
    pairwise = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()  # [i, j]: j..i decay
    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise
    intra = (query @ key.transpose(-1, -2)) * pairwise
    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(
        ut_system, k_beta * cum.exp().unsqueeze(-1), upper=False, unitriangular=True
    )

    state = (
        torch.zeros(batch, heads, key_dim, value_dim, dtype=torch.float32, device=value.device)
        if initial_state is None
        else initial_state.to(device=value.device, dtype=torch.float32)
    )
    query = query * cum.exp().unsqueeze(-1)
    key = key * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]
    output = torch.empty_like(new_values)
    for c in range(chunks):
        v_new = new_values[:, :, c] - k_cumdecay[:, :, c] @ state
        output[:, :, c] = query[:, :, c] @ state + intra[:, :, c] @ v_new
        state = state * chunk_decay[:, :, c] + key[:, :, c].transpose(-1, -2) @ v_new
    output = output.reshape(batch, heads, chunks * chunk_size, value_dim)[:, :, :sequence]
    return output.transpose(1, 2).contiguous().to(input_dtype), state


def causal_depthwise_conv1d(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    *,
    dilation: int = 1,
    activation: Literal["silu"] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal depthwise convolution with an explicit rolling state.

    ``hidden_states [B,C,S]``, ``weight [C,K]``, state ``[B,C,(K-1)*dilation]`` (the last inputs, oldest first).
    Output tap j reads ``x[t - (K-1-j)*dilation]``. Returns (output ``[B,C,S]``, next state).
    """

    if hidden_states.ndim != 3 or weight.ndim != 2:
        raise ValueError("expected hidden_states [B,C,S] and weight [C,K]")
    batch, channels, sequence = hidden_states.shape
    if weight.shape[0] != channels or dilation <= 0:
        raise ValueError("convolution channels/dilation are invalid")
    state_len = (weight.shape[-1] - 1) * dilation
    if initial_state is None:
        state = hidden_states.new_zeros((batch, channels, state_len))
    elif initial_state.shape != (batch, channels, state_len):
        raise ValueError(f"conv state must be {(batch, channels, state_len)}, got {tuple(initial_state.shape)}")
    else:
        state = initial_state
    combined = torch.cat([state, hidden_states], dim=-1).to(weight.dtype)
    output = F.conv1d(combined, weight.unsqueeze(1), groups=channels, dilation=dilation)[..., -sequence:]
    if activation == "silu":
        output = F.silu(output)
    elif activation is not None:
        raise ValueError(f"unsupported activation {activation!r}")
    return output.to(hidden_states.dtype), combined[..., combined.shape[-1] - state_len :].to(state.dtype)


# ------------------------------------------------------------------------------------------------ n-gram hash (PLE)
_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % d for d in range(3, math.isqrt(value) + 1, 2))


def _next_prime(value: int) -> int:
    candidate = value + 1
    while not _is_prime(candidate):
        candidate += 1
    return candidate


@dataclass(frozen=True)
class NGramHashSpec:
    ngram_size: int
    heads_per_ngram: int
    layer_multipliers: torch.Tensor
    head_vocab_sizes: torch.Tensor
    head_offsets: torch.Tensor
    padded_vocab_size: int


def build_ngram_hash_spec(
    unigram_vocab_size: int,
    ngram_size: int,
    heads_per_ngram: int,
    ngram_vocab_size_base: int,
    ple_layer_index: int,
    seed: int,
    divisible_by: int,
) -> NGramHashSpec:
    """SplitMix64 multipliers and prime-sized heads exactly as HF ``Qwen4MoeTextNGramEmbedding`` builds them.

    ``ple_layer_index`` is the position of the layer in ``ple_layer_ids`` (0 for Qwen4-35B-A3B), NOT the decoder
    layer index (1).
    """

    if unigram_vocab_size <= 0 or ngram_size < 2 or heads_per_ngram <= 0 or divisible_by <= 0 or ple_layer_index < 0:
        raise ValueError("invalid n-gram hash dimensions")
    half_bound = max(1, ((1 << 63) - 1) // unigram_vocab_size // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = [
        2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64) % half_bound) + 1
        for index in range(ngram_size)
    ]
    num_heads = (ngram_size - 1) * heads_per_ngram
    first_global_head = ple_layer_index * num_heads
    prime, vocab_sizes = ngram_vocab_size_base - 1, []
    for global_head in range(first_global_head + num_heads):
        prime = _next_prime(prime)
        if global_head >= first_global_head:
            vocab_sizes.append(prime)
    offsets = [sum(vocab_sizes[:i]) for i in range(num_heads)]
    padded = math.ceil(sum(vocab_sizes) / divisible_by) * divisible_by
    return NGramHashSpec(
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        layer_multipliers=torch.tensor(multipliers, dtype=torch.long),
        head_vocab_sizes=torch.tensor(vocab_sizes, dtype=torch.long),
        head_offsets=torch.tensor(offsets, dtype=torch.long),
        padded_vocab_size=padded,
    )


def _shift_right_ignore_eos(token_ids: torch.Tensor, shift: int, eos_token_id: int) -> torch.Tensor:
    """``token_ids[t - shift]`` when it lies in the same EOS-delimited segment as ``t`` (segments split AFTER an EOS)."""

    if shift == 0:
        return token_ids
    batch, sequence = token_ids.shape
    positions = torch.arange(sequence, device=token_ids.device, dtype=torch.long)
    eos_positions = torch.where(token_ids == eos_token_id, positions, -1)
    previous_eos = torch.cat(
        [eos_positions.new_full((batch, 1), -1), torch.cummax(eos_positions, dim=1).values[:, :-1]], dim=1
    )
    position_in_segment = positions.unsqueeze(0) - (previous_eos + 1)
    source = positions - shift
    shifted = token_ids.gather(1, source.clamp_min(0).unsqueeze(0).expand(batch, -1))
    valid = (position_in_segment >= shift) & (source.unsqueeze(0) >= 0)
    return torch.where(valid, shifted, token_ids.new_full((), eos_token_id))


def ngram_token_ids(
    input_ids: torch.Tensor, previous_context: torch.Tensor | None, eos_token_id: int, spec: NGramHashSpec
) -> tuple[torch.Tensor, torch.Tensor]:
    """Table row ids ``[B,S,heads]`` of every bigram/trigram head and the next token-context state ``[B,n-1]``."""

    if input_ids.ndim != 2:
        raise ValueError("input_ids must be [batch, sequence]")
    input_ids = input_ids.long()
    context_len = spec.ngram_size - 1
    if previous_context is None:
        previous_context = input_ids.new_full((input_ids.shape[0], context_len), eos_token_id)
    elif previous_context.shape != (input_ids.shape[0], context_len):
        raise ValueError("previous n-gram context has the wrong shape")
    history = torch.cat([previous_context.long(), input_ids], dim=-1)
    multipliers = spec.layer_multipliers.to(history.device)
    vocab_sizes = spec.head_vocab_sizes.to(history.device)
    offsets = spec.head_offsets.to(history.device)
    shifted = [_shift_right_ignore_eos(history, index, eos_token_id) for index in range(spec.ngram_size)]
    blocks = []
    for ngram in range(2, spec.ngram_size + 1):
        start = (ngram - 2) * spec.heads_per_ngram
        end = start + spec.heads_per_ngram
        mixed = shifted[0] * multipliers[0]
        for position in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, shifted[position] * multipliers[position])
        blocks.append(torch.remainder(mixed.unsqueeze(-1), vocab_sizes[start:end].view(1, 1, -1)) + offsets[start:end])
    ids = torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :]
    return ids, history[:, history.shape[1] - context_len :].clone()


# ------------------------------------------------------------------------------------------------ RoPE
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat([-second, first], dim=-1)


def apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the first ``cos.shape[-1]`` dims of ``x`` (pairs ``(i, i + rotary/2)``); the rest passes through."""

    rotary_dim = cos.shape[-1]
    rotary, passthrough = x[..., :rotary_dim], x[..., rotary_dim:]
    return torch.cat([rotary * cos + rotate_half(rotary) * sin, passthrough], dim=-1)


def rope_cos_sin(
    position_ids: torch.Tensor,
    rotary_dim: int,
    theta: float,
    *,
    mrope_section: tuple[int, ...] = (),
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``cos, sin`` ``[B,S,rotary_dim]`` for ``position_ids`` ``[B,S]`` (text) or ``[3,B,S]`` (T,H,W) .

    Interleaved mRoPE (HF ``recomposition_frequencies``): frequency j takes the H position when ``j % 3 == 1`` and
    ``j < 3*section[1]``, the W position when ``j % 3 == 2`` and ``j < 3*section[2]``, else T. With T == H == W it
    is plain 1-D RoPE.
    """

    if position_ids.ndim == 2:
        position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)
    inverse_frequency = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    freqs = position_ids[..., None].float() * inverse_frequency  # [3,B,S,rotary/2]
    thw = freqs[0].clone()
    if mrope_section:
        for axis, offset in ((1, 1), (2, 2)):
            index = slice(offset, mrope_section[axis] * 3, 3)
            thw[..., index] = freqs[axis][..., index]
    embedding = torch.cat([thw, thw], dim=-1)
    return embedding.cos().to(dtype), embedding.sin().to(dtype)


# ------------------------------------------------------------------------------------------------ QSA token selection
def qsa_selected_token_mask(
    query: torch.Tensor,
    raw_keys: torch.Tensor,
    full_cos: torch.Tensor,
    full_sin: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    token_budget: int,
    compress_ratio: int,
    eps: float,
) -> torch.Tensor:
    """Dense CPU oracle of the QSA indexer: block top-k selection plus the causal incomplete tail.

    ``query [B,Q,index_heads,Dk]`` (raw projection), ``raw_keys [B,K,Dk]`` (raw per-token index keys, no norm/RoPE),
    ``attention_mask [B,1,Q,K]`` causal (bool visible, or float 0/-inf). For each query: the complete groups of
    ``compress_ratio`` visible tokens are mean-pooled (FP32 mean, cast back), k-normed, RoPE'd at the group's first
    position, scored ``sum_h relu(q_h . k) / sqrt(Dk)`` and the best ``budget / ratio`` groups are expanded to
    tokens; the 0..ratio-1 tokens of the incomplete group are always added. Returns a mask shaped like
    ``attention_mask``.
    """

    batch, query_length, index_heads, head_dim = query.shape
    if raw_keys.shape[:2] != (batch, attention_mask.shape[-1]) or raw_keys.shape[-1] != head_dim:
        raise ValueError("raw QSA key shape does not match mask/query")
    if token_budget % compress_ratio:
        raise ValueError("QSA token budget must divide by the compression ratio")
    current_cos = full_cos[:, -query_length:, :].unsqueeze(2)
    current_sin = full_sin[:, -query_length:, :].unsqueeze(2)
    query = apply_partial_rope(zero_centered_rms_norm(query, q_norm_weight, eps), current_cos, current_sin)
    visible = attention_mask if attention_mask.dtype == torch.bool else attention_mask == 0
    selected = torch.full(
        (batch, query_length, token_budget + compress_ratio - 1), -1, dtype=torch.int32, device=query.device
    )
    block_topk = token_budget // compress_ratio
    for b in range(batch):
        for q in range(query_length):
            local_visible = torch.nonzero(visible[b, 0, q], as_tuple=False).flatten()
            complete = local_visible.numel() // compress_ratio
            if complete:
                block_tokens = local_visible[: complete * compress_ratio].view(complete, compress_ratio)
                groups = raw_keys[b].index_select(0, block_tokens.flatten()).view(complete, compress_ratio, head_dim)
                pooled = zero_centered_rms_norm(groups.float().mean(1).to(raw_keys.dtype), k_norm_weight, eps)
                starts = block_tokens[:, 0]
                block_keys = apply_partial_rope(
                    pooled, full_cos[b].index_select(0, starts), full_sin[b].index_select(0, starts)
                )
                scores = torch.relu(query[b, q].float() @ block_keys.float().T).sum(dim=0) / math.sqrt(head_dim)
                chosen = scores.topk(min(block_topk, complete), dim=0).indices
                chosen_tokens = block_tokens.index_select(0, chosen).flatten()
            else:
                chosen_tokens = local_visible.new_empty((0,))
            chosen_tokens = torch.cat([chosen_tokens, local_visible[complete * compress_ratio :]]).to(torch.int32)
            selected[b, q, : chosen_tokens.numel()] = chosen_tokens

    key_length = attention_mask.shape[-1]
    output = torch.zeros((*selected.shape[:-1], key_length + 1), device=query.device, dtype=torch.bool)
    output = output.scatter(-1, torch.where(selected >= 0, selected, key_length).long(), True)[..., :key_length]
    output = output.unsqueeze(1)
    if attention_mask.is_floating_point():
        output = torch.where(output, attention_mask.new_zeros(()), torch.finfo(attention_mask.dtype).min)
    return output
