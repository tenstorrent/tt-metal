# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared PyTorch golden functions for ``ttnn.transformer`` operations.

The mathematical references in this module are production-owned so tests,
sweeps, and operation registration all use the same implementation.
"""

from __future__ import annotations

import math
from typing import Optional

from ttnn.decorators import set_golden_comparison_config

# Head dims (k_dim, v_dim) are supplied by each test, not baked in here. MASKED_INDEX is the op's sentinel.
MASKED_INDEX = 0xFFFFFFFF  # sentinel: a masked slot (scores -inf, contributes 0); a contiguous tail per row
SENTINEL = -1  # masked/invalid block id; contiguous tail per (group, query) row
BLK_KV = 128  # MSA block size in tokens (= 4 tile-rows)
SCALE_BLOCK_WIDTH = 128  # latent columns sharing one FP32 scale in a scaled-FP8 sparse KV row


def _scalar(value, default=None):
    import torch

    if value is None:
        return default
    if isinstance(value, torch.Tensor):
        return value.reshape(-1)[0].item() if value.numel() else default
    return value


def _repeat_kv_heads(tensor, num_query_heads):
    num_kv_heads = tensor.shape[1]
    if num_kv_heads == num_query_heads:
        return tensor
    if num_query_heads % num_kv_heads != 0:
        raise ValueError(f"Q heads ({num_query_heads}) must be divisible by KV heads ({num_kv_heads})")
    return tensor.repeat_interleave(num_query_heads // num_kv_heads, dim=1)


def _paged_cache_view(cache, paged_cache_geometry, head_dim):
    """Apply an explicit logical view to a physically shared paged-cache buffer."""
    if paged_cache_geometry is None:
        return cache

    block_size = int(paged_cache_geometry.block_size)
    num_kv_heads = int(paged_cache_geometry.num_kv_heads)
    if block_size == 0 and num_kv_heads == 0:
        return cache
    if block_size <= 0 or num_kv_heads <= 0:
        raise ValueError("paged_cache_geometry requires positive block_size and num_kv_heads")

    expected_elements = num_kv_heads * block_size * int(head_dim)
    actual_elements = cache.shape[1] * cache.shape[2] * cache.shape[3]
    if expected_elements != actual_elements:
        raise ValueError(
            "paged_cache_geometry must preserve elements per page: "
            f"view has {expected_elements}, cache has {actual_elements}"
        )
    return cache.reshape(cache.shape[0], num_kv_heads, block_size, int(head_dim))


def _paged_to_contiguous(cache, page_table):
    """Reconstruct logical [B, H, S, D] cache rows from [P, H, block, D] pages."""
    import torch

    if cache.ndim != 4:
        raise ValueError(f"Paged cache must have rank 4 [P,H,B,D], got shape {tuple(cache.shape)}")
    if page_table.ndim < 2:
        raise ValueError(f"Page table must have rank >= 2, got shape {tuple(page_table.shape)}")
    page_table = page_table.long().reshape(page_table.shape[0], -1)
    num_pages, num_heads, block_size, head_dim = cache.shape
    rows = []
    for page_row in page_table:
        if torch.any((page_row < 0) | (page_row >= num_pages)):
            raise ValueError(f"Page table contains an index outside [0, {num_pages})")
        physical_pages = page_row
        row = cache[physical_pages].permute(1, 0, 2, 3).reshape(num_heads, -1, head_dim)
        rows.append(row)
    return torch.stack(rows)


def _gather_paged_cache_positions(cache, page_row, cache_positions):
    """Gather one user's cache positions in the requested logical order."""
    import torch

    page_row = page_row.long().reshape(-1)
    cache_positions = cache_positions.long().reshape(-1)
    block_size = cache.shape[2]
    logical_pages = torch.div(cache_positions, block_size, rounding_mode="floor")
    if torch.any((logical_pages < 0) | (logical_pages >= page_row.numel())):
        raise ValueError("Requested cache position is outside the page-table capacity")

    physical_pages = page_row[logical_pages]
    if torch.any((physical_pages < 0) | (physical_pages >= cache.shape[0])):
        raise ValueError(f"Page table contains an index outside [0, {cache.shape[0]})")
    offsets = cache_positions.remainder(block_size)
    tokens = [cache[int(physical_page), :, int(offset), :] for physical_page, offset in zip(physical_pages, offsets)]
    return torch.stack(tokens, dim=1).unsqueeze(0)


def _window_mask(
    query_length,
    key_length,
    *,
    is_causal,
    sliding_window_size=None,
    query_start=None,
    device=None,
):
    import torch

    query_start = max(0, key_length - query_length) if query_start is None else int(query_start)
    query_positions = torch.arange(query_start, query_start + query_length, device=device).unsqueeze(1)
    key_positions = torch.arange(key_length, device=device).unsqueeze(0)

    allowed = torch.ones((query_length, key_length), dtype=torch.bool, device=device)
    if is_causal:
        allowed &= key_positions <= query_positions
    if sliding_window_size is not None:
        window = int(sliding_window_size)
        if is_causal:
            allowed &= key_positions > query_positions - window
        else:
            half_window = window // 2
            allowed &= (key_positions >= query_positions - half_window) & (
                key_positions <= query_positions + half_window
            )
    return allowed


def _cu_window_mask(query_length, key_length, cu_window_seqlens, query_start, device):
    import torch

    boundaries = cu_window_seqlens.reshape(-1).long()
    query_positions = torch.arange(query_start, query_start + query_length, device=device)
    key_positions = torch.arange(key_length, device=device)
    allowed = torch.zeros((query_length, key_length), dtype=torch.bool, device=device)
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        allowed |= ((query_positions >= start) & (query_positions < stop)).unsqueeze(1) & (
            (key_positions >= start) & (key_positions < stop)
        ).unsqueeze(0)
    return allowed


def _scaled_attention(
    query,
    key,
    value,
    *,
    attn_mask=None,
    is_causal=False,
    scale=None,
    sliding_window_size=None,
    attention_sink=None,
    query_start=None,
    cu_window_seqlens=None,
):
    """Dense grouped-query attention with TTNN masking and sink semantics."""
    import torch

    num_query_heads = query.shape[1]
    key = _repeat_kv_heads(key, num_query_heads)
    value = _repeat_kv_heads(value, num_query_heads)
    query_length = query.shape[-2]
    key_length = key.shape[-2]
    scale = query.shape[-1] ** -0.5 if scale is None else scale

    explicit_mask = attn_mask
    needs_position_mask = is_causal or sliding_window_size is not None or cu_window_seqlens is not None
    if needs_position_mask:
        if cu_window_seqlens is not None:
            position_mask = _cu_window_mask(
                query_length,
                key_length,
                cu_window_seqlens,
                int(_scalar(query_start, 0)),
                query.device,
            )
        else:
            position_mask = _window_mask(
                query_length,
                key_length,
                is_causal=is_causal,
                sliding_window_size=sliding_window_size,
                query_start=query_start,
                device=query.device,
            )
        position_mask = position_mask.reshape(1, 1, query_length, key_length)
        if explicit_mask is None:
            explicit_mask = position_mask
        else:
            explicit_mask = explicit_mask[..., :query_length, :key_length]
            if explicit_mask.dtype == torch.bool:
                explicit_mask = explicit_mask & position_mask
            else:
                explicit_mask = explicit_mask.masked_fill(~position_mask, float("-inf"))

    if attention_sink is None:
        # TTNN accepts mixed Q/K/V formats, while PyTorch SDPA requires one dtype.
        key = key.to(query.dtype)
        value = value.to(query.dtype)
        return torch.nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=explicit_mask,
            scale=scale,
            is_causal=False,
        )

    scores = torch.matmul(query.float(), key.transpose(-2, -1).float()) * scale
    if explicit_mask is not None:
        explicit_mask = explicit_mask[..., :query_length, :key_length]
        if explicit_mask.dtype == torch.bool:
            scores = scores.masked_fill(~explicit_mask, float("-inf"))
        else:
            scores = scores + explicit_mask

    sink = attention_sink.float()
    if sink.ndim == 2 and sink.shape[0] == num_query_heads:
        # Decode stores one value per head in column 0 of a [heads, TILE_WIDTH] tile.
        sink = sink[:, :1].reshape(1, num_query_heads, 1, 1)
    elif sink.ndim == 1:
        sink = sink.reshape(1, -1, 1, 1)
    elif sink.shape[-1] == num_query_heads and sink.shape[1] != num_query_heads:
        sink = sink.permute(0, 3, 1, 2)
    sink = sink.expand(scores.shape[0], num_query_heads, query_length, 1) * scale
    probabilities = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)[..., :-1]
    return torch.matmul(probabilities, value.float()).to(query.dtype)


def scaled_dot_product_attention_golden(
    input_tensor_q,
    input_tensor_k,
    input_tensor_v,
    *,
    attn_mask=None,
    is_causal=True,
    scale=None,
    sliding_window_size=None,
    attention_sink=None,
    cu_window_seqlens=None,
    windowed_q_token_offset=0,
    windowed_q_token_offset_tensor=None,
    **_,
):
    query_offset = _scalar(windowed_q_token_offset_tensor, windowed_q_token_offset)
    return _scaled_attention(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        attn_mask=attn_mask,
        is_causal=is_causal,
        scale=scale,
        sliding_window_size=sliding_window_size,
        attention_sink=attention_sink,
        query_start=query_offset if cu_window_seqlens is not None else None,
        cu_window_seqlens=cu_window_seqlens,
    )


def _chunked_paged_attention(
    input_tensor_q,
    input_tensor_k,
    input_tensor_v,
    page_table_tensor,
    chunk_start_idx,
    *,
    scale=None,
    paged_cache_geometry=None,
    sliding_window_size=None,
    attention_sink=None,
):
    input_tensor_k = _paged_cache_view(input_tensor_k, paged_cache_geometry, input_tensor_q.shape[-1])
    input_tensor_v = _paged_cache_view(input_tensor_v, paged_cache_geometry, input_tensor_q.shape[-1])
    key = _paged_to_contiguous(input_tensor_k, page_table_tensor)
    value = _paged_to_contiguous(input_tensor_v, page_table_tensor)
    chunk_start_idx = int(_scalar(chunk_start_idx, 0))
    key_length = min(key.shape[-2], chunk_start_idx + input_tensor_q.shape[-2])
    return _scaled_attention(
        input_tensor_q,
        key[..., :key_length, :],
        value[..., :key_length, :],
        is_causal=True,
        scale=scale,
        query_start=chunk_start_idx,
        sliding_window_size=sliding_window_size,
        attention_sink=attention_sink,
    )


def chunked_scaled_dot_product_attention_golden(
    input_tensor_q,
    input_tensor_k,
    input_tensor_v,
    page_table_tensor,
    chunk_start_idx=None,
    *,
    chunk_start_idx_tensor=None,
    scale=None,
    paged_cache_geometry=None,
    sliding_window_size=None,
    attention_sink=None,
    **_,
):
    runtime_start = chunk_start_idx_tensor if chunk_start_idx_tensor is not None else chunk_start_idx
    return _chunked_paged_attention(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        page_table_tensor,
        runtime_start,
        scale=scale,
        paged_cache_geometry=paged_cache_geometry,
        sliding_window_size=sliding_window_size,
        attention_sink=attention_sink,
    )


def joint_scaled_dot_product_attention_golden(
    input_tensor_q,
    input_tensor_k,
    input_tensor_v,
    joint_tensor_q,
    joint_tensor_k,
    joint_tensor_v,
    *,
    joint_strategy,
    scale=None,
    **_,
):
    import torch

    if joint_strategy != "rear":
        raise ValueError(f"Only joint_strategy='rear' is supported, got {joint_strategy!r}")
    sequence_length = input_tensor_q.shape[-2]
    query = torch.cat([input_tensor_q, joint_tensor_q], dim=-2)
    key = torch.cat([input_tensor_k, joint_tensor_k], dim=-2)
    value = torch.cat([input_tensor_v, joint_tensor_v], dim=-2)
    output = _scaled_attention(query, key, value, scale=scale)
    return output[..., :sequence_length, :], output[..., sequence_length:, :]


def scaled_dot_product_attention_reference(Q, K, V, start_indices, padded_layer_len, scale, is_causal=True):
    """Decode reference migrated from ``mla_test_utils.py``."""
    import torch

    b, nh, _, _ = Q.shape  # b, nh, 1, d
    _, nkv, _, _ = K.shape

    attn_mask = None
    if is_causal:
        attn_mask = torch.zeros((b, nh, 1, padded_layer_len))
        for i in range(b):
            start_idx = start_indices[i]
            attn_mask[i, :, :, start_idx + 1 :] = torch.finfo(torch.float32).min
    else:
        raise ValueError("Non-causal attention is not supported in this function.")

    Q_slice = Q[:, :nh, :, :]  # b, nh, 1, d
    K_slice = K[:, :nkv, :padded_layer_len, :]  # b, nkv, S, d
    K_slice = torch.cat([K_slice[:, i : i + 1, :, :].repeat(1, nh // nkv, 1, 1) for i in range(nkv)], dim=1)
    V_slice = V[:, :, :padded_layer_len, :]  # b, nkv, S, d
    V_slice = torch.cat([V_slice[:, i : i + 1, :, :].repeat(1, nh // nkv, 1, 1) for i in range(nkv)], dim=1)
    attn_mask_slice = attn_mask[:, :nh, :, :]  # b, nh, 1, S
    out = torch.nn.functional.scaled_dot_product_attention(
        Q_slice, K_slice, V_slice, attn_mask_slice, scale=scale, is_causal=False
    )  # b, nh, 1, d

    return out


def scaled_dot_product_attention_reference_prefill(Q, K, V, scale, is_causal=True):
    """
    Memory-efficient full-sequence causal SDPA reference.
    Q: (B, nh, S, d_qk), K/V: (B, nkv, S, d)

    Chunks over heads (and, only for very long sequences, the Q sequence) so
    the [B, nh, S, S] attention matrix never materializes at full size — CPU
    SDPA's math kernel otherwise allocates it in fp32 and OOMs on large
    nh/batch/seq configs. GQA heads are gathered per head-chunk (HEAD_CHUNK at
    a time) rather than expanding the whole KV tensor up front via
    repeat_interleave (a copy).

    Within a head-chunk we keep the fast fused/flash SDPA kernel via the
    is_causal flag whenever the Q-chunk spans the whole sequence; an explicit
    causal mask (which forces the slow O(S^2) math kernel) is only built for
    offset Q-chunks, i.e. when S > SEQ_CHUNK.
    """
    import torch

    SEQ_CHUNK = 4096
    HEAD_CHUNK = 16

    # TTNN accepts mixed Q/K/V formats; PyTorch SDPA requires one dtype.
    K = K.to(Q.dtype)
    V = V.to(Q.dtype)

    B, nh, S, _ = Q.shape
    _, nkv, _, _ = V.shape
    Dv = V.shape[-1]
    head_rep = nh // nkv

    attn_out = torch.empty(B, nh, S, Dv, dtype=Q.dtype)
    for h_start in range(0, nh, HEAD_CHUNK):
        h_end = min(h_start + HEAD_CHUNK, nh)
        # Map each Q head in the chunk to its KV head (GQA broadcast) without
        # copying the full KV tensor — gather is limited to HEAD_CHUNK heads.
        kv_idx = torch.arange(h_start, h_end) // head_rep
        k_heads = K[:, kv_idx]
        v_heads = V[:, kv_idx]
        q_heads = Q[:, h_start:h_end]
        for seq_start in range(0, S, SEQ_CHUNK):
            seq_end = min(seq_start + SEQ_CHUNK, S)
            q_chunk = q_heads[:, :, seq_start:seq_end]
            if is_causal and seq_start == 0 and seq_end == S:
                # Full-sequence chunk: the square is_causal flag is exactly
                # correct and lets PyTorch pick the fast fused kernel.
                out = torch.nn.functional.scaled_dot_product_attention(
                    q_chunk, k_heads, v_heads, scale=scale, is_causal=True
                )
            elif is_causal:
                # Offset Q-chunk: the square is_causal flag doesn't apply, so
                # build the explicit causal mask for this chunk's positions.
                q_pos = torch.arange(seq_start, seq_end).unsqueeze(1)
                k_pos = torch.arange(seq_end).unsqueeze(0)
                mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
                out = torch.nn.functional.scaled_dot_product_attention(
                    q_chunk, k_heads[:, :, :seq_end], v_heads[:, :, :seq_end], attn_mask=mask, scale=scale
                )
            else:
                out = torch.nn.functional.scaled_dot_product_attention(q_chunk, k_heads, v_heads, scale=scale)
            attn_out[:, h_start:h_end, seq_start:seq_end] = out

    return attn_out


def _decode_layout(input_tensor_q):
    """Move a public decode query from [1, batch, heads, dim] onto [batch, heads, 1, dim]."""
    if input_tensor_q.ndim != 4 or input_tensor_q.shape[0] != 1:
        raise ValueError(f"Decode query must be [1, B, NH, D], got shape {tuple(input_tensor_q.shape)}")
    return input_tensor_q.permute(1, 2, 0, 3)


def _decode_attention_mask(mask, num_heads):
    """Move a decode mask from [batch, 1, heads, keys] onto [batch, heads, query, keys]."""
    if mask.ndim == 4 and mask.shape[1] == 1 and mask.shape[2] == num_heads:
        return mask.permute(0, 2, 1, 3)
    return mask


def _decode_batch_sink(attention_sink, batch, batch_index):
    # A rank-2 decode sink is [heads, TILE_WIDTH] and is shared across the batch.
    if attention_sink is None or attention_sink.ndim < 3 or attention_sink.shape[0] != batch:
        return attention_sink
    return attention_sink[batch_index : batch_index + 1]


def _decode_attention(
    input_tensor_q,
    input_tensor_k,
    input_tensor_v,
    *,
    cur_pos=None,
    cur_pos_tensor=None,
    attn_mask=None,
    is_causal=True,
    scale=None,
    sliding_window_size=None,
    attention_sink=None,
    share_cache=False,
):
    import torch

    query = _decode_layout(input_tensor_q)
    batch, num_heads, _, _ = query.shape
    positions = cur_pos_tensor if cur_pos_tensor is not None else cur_pos
    if positions is None or (not isinstance(positions, torch.Tensor) and len(positions) == 0):
        positions = [input_tensor_k.shape[-2] - 1] * batch
    if isinstance(positions, torch.Tensor):
        positions = positions.reshape(-1).tolist()

    outputs = []
    for batch_index in range(batch):
        # The non-causal decode reader attends the whole cache; cur_pos only bounds causal decode.
        position = int(positions[batch_index % len(positions)]) if is_causal else input_tensor_k.shape[-2] - 1
        if position < 0:
            outputs.append(query.new_zeros((1, num_heads, 1, input_tensor_v.shape[-1])))
            continue
        cache_batch = 0 if share_cache or input_tensor_k.shape[0] == 1 else batch_index
        key = input_tensor_k[cache_batch : cache_batch + 1, :, : position + 1]
        value = input_tensor_v[cache_batch : cache_batch + 1, :, : position + 1]
        mask = None
        if attn_mask is not None:
            # A mask batch of 1 is broadcast across KV batches, matching the decode reader.
            mask_batch = batch_index % attn_mask.shape[0]
            mask = attn_mask[mask_batch : mask_batch + 1, ..., : position + 1]
            mask = _decode_attention_mask(mask, num_heads)
        sink = _decode_batch_sink(attention_sink, batch, batch_index)
        outputs.append(
            _scaled_attention(
                query[batch_index : batch_index + 1],
                key,
                value,
                attn_mask=mask,
                is_causal=is_causal,
                scale=scale,
                sliding_window_size=sliding_window_size,
                attention_sink=sink,
                query_start=position,
            )
        )
    return torch.cat(outputs, dim=0).permute(2, 0, 1, 3)


def scaled_dot_product_attention_decode_golden(
    input_tensor_q,
    input_tensor_k,
    input_tensor_v,
    *,
    is_causal=True,
    attn_mask=None,
    cur_pos=(),
    cur_pos_tensor=None,
    attention_sink=None,
    scale=None,
    sliding_window_size=None,
    share_cache=None,
    **_,
):
    return _decode_attention(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        cur_pos=cur_pos,
        cur_pos_tensor=cur_pos_tensor,
        attn_mask=attn_mask,
        is_causal=is_causal,
        scale=scale,
        sliding_window_size=sliding_window_size,
        attention_sink=attention_sink,
        share_cache=bool(share_cache),
    )


def _paged_circular_decode_attention(
    input_tensor_q,
    input_tensor_k,
    input_tensor_v,
    page_table_tensor,
    *,
    cur_pos_tensor,
    cache_position_modulo,
    attn_mask,
    is_causal,
    scale,
    sliding_window_size,
    attention_sink,
):
    import torch

    if cur_pos_tensor is None:
        raise ValueError("cache_position_modulo requires cur_pos_tensor to define logical cache order")

    batch = page_table_tensor.shape[0]
    query = _decode_layout(input_tensor_q)
    if query.shape[0] != batch:
        raise ValueError(f"Query batch size {query.shape[0]} does not match page-table batch size {batch}")

    positions = cur_pos_tensor.reshape(-1).tolist()
    if len(positions) not in (1, batch):
        raise ValueError(f"cur_pos_tensor must contain 1 or {batch} positions, got {len(positions)}")

    modulo = int(cache_position_modulo)
    block_size = input_tensor_k.shape[2]
    page_capacity = page_table_tensor.reshape(batch, -1).shape[-1] * block_size
    if modulo <= 0 or modulo % block_size != 0 or modulo > page_capacity:
        raise ValueError(f"cache_position_modulo must be positive, block-aligned, and <= {page_capacity}; got {modulo}")
    window = modulo if sliding_window_size is None else int(sliding_window_size)
    if window <= 0 or window > modulo:
        raise ValueError(f"sliding_window_size must be in [1, {modulo}], got {window}")

    outputs = []
    for batch_index in range(batch):
        position = int(positions[batch_index % len(positions)])
        query_row = query[batch_index : batch_index + 1]
        if position < 0:
            outputs.append(query_row.new_zeros((*query_row.shape[:-1], input_tensor_v.shape[-1])))
            continue

        logical_start = max(0, position + 1 - window)
        logical_positions = torch.arange(
            logical_start,
            position + 1,
            dtype=torch.long,
            device=page_table_tensor.device,
        )
        cache_positions = logical_positions.remainder(modulo)
        key = _gather_paged_cache_positions(input_tensor_k, page_table_tensor[batch_index], cache_positions)
        value = _gather_paged_cache_positions(input_tensor_v, page_table_tensor[batch_index], cache_positions)

        mask = None
        if attn_mask is not None:
            mask_row = attn_mask[batch_index % attn_mask.shape[0] : batch_index % attn_mask.shape[0] + 1]
            if mask_row.shape[-1] > position:
                mask_indices = logical_positions
            elif mask_row.shape[-1] >= modulo:
                mask_indices = cache_positions
            else:
                raise ValueError("Attention mask is too short for circular-cache logical or physical positions")
            mask = mask_row.index_select(-1, mask_indices.to(mask_row.device))
            mask = _decode_attention_mask(mask, query_row.shape[1])

        sink = _decode_batch_sink(attention_sink, batch, batch_index)
        outputs.append(
            _scaled_attention(
                query_row,
                key,
                value,
                attn_mask=mask,
                # The gathered keys already contain only the permitted logical
                # prefix/window in chronological order.
                is_causal=False,
                scale=scale,
                attention_sink=sink,
            )
        )

    return torch.cat(outputs, dim=0).permute(2, 0, 1, 3)


def paged_scaled_dot_product_attention_decode_golden(
    input_tensor_q,
    input_tensor_k,
    input_tensor_v,
    page_table_tensor,
    *,
    is_causal=True,
    attn_mask=None,
    cur_pos_tensor=None,
    attention_sink=None,
    scale=None,
    sliding_window_size=None,
    paged_cache_geometry=None,
    cache_position_modulo=None,
    **_,
):
    input_tensor_k = _paged_cache_view(input_tensor_k, paged_cache_geometry, input_tensor_q.shape[-1])
    input_tensor_v = _paged_cache_view(input_tensor_v, paged_cache_geometry, input_tensor_q.shape[-1])
    if cache_position_modulo is not None:
        return _paged_circular_decode_attention(
            input_tensor_q,
            input_tensor_k,
            input_tensor_v,
            page_table_tensor,
            cur_pos_tensor=cur_pos_tensor,
            cache_position_modulo=cache_position_modulo,
            attn_mask=attn_mask,
            is_causal=is_causal,
            scale=scale,
            sliding_window_size=sliding_window_size,
            attention_sink=attention_sink,
        )

    key = _paged_to_contiguous(input_tensor_k, page_table_tensor)
    value = _paged_to_contiguous(input_tensor_v, page_table_tensor)
    return _decode_attention(
        input_tensor_q,
        key,
        value,
        cur_pos_tensor=cur_pos_tensor,
        attn_mask=attn_mask,
        is_causal=is_causal,
        scale=scale,
        sliding_window_size=sliding_window_size,
        attention_sink=attention_sink,
    )


def flash_mla_prefill_golden(
    input_tensor_q,
    input_tensor_k,
    head_dim_v=None,
    *,
    input_tensor_v=None,
    attn_mask=None,
    is_causal=True,
    scale=None,
    **_,
):
    import torch

    if input_tensor_v is not None:
        value = input_tensor_v
    elif isinstance(head_dim_v, torch.Tensor):
        value = head_dim_v
    else:
        value = input_tensor_k[..., : int(head_dim_v)]
    if attn_mask is None:
        return scaled_dot_product_attention_reference_prefill(
            input_tensor_q,
            input_tensor_k,
            value,
            input_tensor_q.shape[-1] ** -0.5 if scale is None else scale,
            is_causal,
        )
    return _scaled_attention(
        input_tensor_q,
        input_tensor_k,
        value,
        attn_mask=attn_mask,
        is_causal=is_causal,
        scale=scale,
    )


def chunked_flash_mla_prefill_golden(
    input_tensor_q,
    input_tensor_k,
    head_dim_v,
    page_table_tensor,
    chunk_start_idx,
    *,
    scale=None,
    **_,
):
    value = input_tensor_k[..., : int(head_dim_v)]
    return _chunked_paged_attention(
        input_tensor_q,
        input_tensor_k,
        value,
        page_table_tensor,
        chunk_start_idx,
        scale=scale,
    )


def flash_multi_latent_attention_decode_golden(
    input_tensor_q,
    input_tensor_k,
    input_tensor_v=None,
    head_dim_v=None,
    **kwargs,
):
    value = input_tensor_k[..., : int(head_dim_v)] if input_tensor_v is None else input_tensor_v
    return scaled_dot_product_attention_decode_golden(
        input_tensor_q,
        input_tensor_k,
        value,
        **kwargs,
    )


def paged_flash_multi_latent_attention_decode_golden(
    input_tensor_q,
    input_tensor_k,
    input_tensor_v=None,
    head_dim_v=None,
    page_table_tensor=None,
    **kwargs,
):
    value = input_tensor_k[..., : int(head_dim_v)] if input_tensor_v is None else input_tensor_v
    return paged_scaled_dot_product_attention_decode_golden(
        input_tensor_q,
        input_tensor_k,
        value,
        page_table_tensor,
        **kwargs,
    )


def sparse_mla(q, kvpe, indices, scale, v_dim, attention_sink=None):
    """Torch reference for the sparse-MLA prefill op. Absorbed MQA over the top-k selected latents named by
    `indices` (one shared latent KV head); masking is baked into `indices` (index == MASKED_INDEX scores -inf).
    Dims are derived from the inputs; V is the leading `v_dim` cols of the K_DIM-wide kvpe.
        q [1,H,S,K_DIM], kvpe [T,K_DIM], indices [1,1,S,k] uint32  ->  out [1,H,S,v_dim]
    """
    import torch

    B, H, S, Dk = q.shape
    k = indices.shape[-1]
    T = kvpe.shape[0]
    # TTNN accepts mixed Q/KV formats; both contractions need one dtype, while the output follows Q.
    compute_dtype = torch.promote_types(q.dtype, kvpe.dtype)
    output_dtype = q.dtype
    q = q.to(compute_dtype)
    kvpe = kvpe.to(compute_dtype)
    idx = indices.reshape(B, S, k)
    masked = idx == MASKED_INDEX
    idx_safe = torch.where(masked, torch.zeros_like(idx), idx).to(torch.int64)  # clamp sentinels in-bounds
    kv = kvpe.unsqueeze(0).expand(B, T, Dk)
    sel = torch.gather(  # gather the k selected KV rows (shared across heads): [B,T,Dk] -> [B,S,k,Dk]
        kv.unsqueeze(1).expand(B, S, T, Dk),
        2,
        idx_safe.view(B, S, k, 1).expand(B, S, k, Dk),
    )
    scores = torch.einsum("bhsd,bsjd->bhsj", q, sel) * scale  # full-K_DIM scores [B,H,S,k]
    scores = scores.masked_fill(masked.view(B, 1, S, k), float("-inf"))
    if attention_sink is not None:
        sink_scores = attention_sink.float().expand(B, H, S, 1) * scale
        scores = torch.cat([scores, sink_scores], dim=-1)
    probs = scores.softmax(dim=-1, dtype=torch.float32).to(compute_dtype)
    if attention_sink is not None:
        probs = probs[..., :-1]
    out = torch.einsum("bhsj,bsjd->bhsd", probs, sel[..., :v_dim])  # weighted sum of V views [B,H,S,v_dim]
    return out.to(output_dtype)


def _unpack_scaled_fp8_kv(kv, latent_dim, rope_dim):
    """Decode packed [FP8 latent | FP32 scales | BF16 RoPE] rows into logical BF16 [scaled latent || RoPE]."""
    import torch

    if kv.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise ValueError(
            f"Scaled-FP8 sparse KV must keep its packed bytes as float8_e4m3fn or uint8, got {kv.dtype}; "
            "value-converted packed rows cannot be decoded"
        )
    if latent_dim % SCALE_BLOCK_WIDTH != 0:
        raise ValueError(f"Scaled-FP8 latent width {latent_dim} must be a multiple of {SCALE_BLOCK_WIDTH}")
    num_scales = latent_dim // SCALE_BLOCK_WIDTH
    rope_offset = latent_dim + 4 * num_scales
    packed_width = rope_offset + 2 * rope_dim
    if kv.shape[-1] != packed_width:
        raise ValueError(f"Scaled-FP8 sparse KV width must be {packed_width}, got {kv.shape[-1]}")

    prefix = kv.shape[:-1]
    raw = kv.contiguous().view(torch.uint8)
    latent = raw[..., :latent_dim].contiguous().view(torch.float8_e4m3fn).float()
    scales = raw[..., latent_dim:rope_offset].contiguous().view(torch.float32).reshape(*prefix, num_scales)
    rope = raw[..., rope_offset:].contiguous().view(torch.bfloat16).reshape(*prefix, rope_dim)
    scaled = latent * scales.repeat_interleave(SCALE_BLOCK_WIDTH, dim=-1)
    return torch.cat((scaled.to(torch.bfloat16), rope), dim=-1)


def _remap_block_cyclic_sparse_indices(
    indices,
    cache_length,
    *,
    block_cyclic_sp_axis,
    block_cyclic_chunk_local,
    block_cyclic_cache_tp_sharded,
    mesh_shape,
):
    """Map natural token indices onto the physical slab-major cache order used by sparse SDPA."""
    import torch

    if block_cyclic_sp_axis is None:
        if block_cyclic_chunk_local is not None or block_cyclic_cache_tp_sharded:
            raise ValueError("Block-cyclic chunk/TP metadata requires block_cyclic_sp_axis")
        return indices
    if block_cyclic_chunk_local is None:
        raise ValueError("block_cyclic_sp_axis and block_cyclic_chunk_local must be supplied together")
    if mesh_shape is None:
        raise ValueError("Block-cyclic sparse SDPA golden requires mesh-shape metadata from preprocessing")

    mesh_shape = tuple(int(dimension) for dimension in mesh_shape)
    sp_axis = int(block_cyclic_sp_axis)
    if not 0 <= sp_axis < len(mesh_shape):
        raise ValueError(f"block_cyclic_sp_axis {sp_axis} is outside mesh shape {mesh_shape}")
    sp = mesh_shape[sp_axis]
    tp = math.prod(mesh_shape) // sp
    chunk_local = int(block_cyclic_chunk_local)
    stripes = sp
    stripe_chunk = chunk_local
    if block_cyclic_cache_tp_sharded:
        if chunk_local % tp != 0:
            raise ValueError(f"block_cyclic_chunk_local {chunk_local} must be divisible by TP size {tp}")
        stripes = sp * tp
        stripe_chunk = chunk_local // tp
    if stripes <= 0 or stripe_chunk <= 0 or cache_length % stripes != 0:
        raise ValueError(
            f"Invalid block-cyclic layout: cache length {cache_length}, stripes {stripes}, chunk {stripe_chunk}"
        )
    shard_length = cache_length // stripes
    if shard_length % stripe_chunk != 0:
        raise ValueError(f"Block-cyclic chunk {stripe_chunk} must divide per-stripe cache length {shard_length}")

    logical_indices = indices.to(torch.int64)
    valid = (logical_indices >= 0) & (logical_indices != MASKED_INDEX)
    if bool(torch.any(logical_indices[valid] >= cache_length)):
        raise ValueError(f"Sparse SDPA index is outside cache length {cache_length}")
    safe_indices = torch.where(valid, logical_indices, torch.zeros_like(logical_indices))
    block_index = safe_indices // stripe_chunk
    slab = block_index // stripes
    stripe = block_index - slab * stripes
    physical_indices = safe_indices + stripe * (shard_length - stripe_chunk) - slab * stripe_chunk * (stripes - 1)
    return torch.where(valid, physical_indices, logical_indices)


def sparse_sdpa_golden(
    q,
    kv,
    indices,
    v_dim,
    *,
    kv_format=None,
    scale=None,
    cache_batch_idx=None,
    attention_sink=None,
    **execution_options,
):
    import torch

    block_cyclic_sp_axis = execution_options.get("block_cyclic_sp_axis")
    block_cyclic_chunk_local = execution_options.get("block_cyclic_chunk_local")
    block_cyclic_cache_tp_sharded = execution_options.get("block_cyclic_cache_tp_sharded", False)
    mesh_shape = execution_options.get("_ttnn_sparse_sdpa_mesh_shape")
    packed_kv = execution_options.get("_ttnn_sparse_sdpa_packed_kv")
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    cache_batch_idx = int(_scalar(cache_batch_idx, 0))
    if getattr(kv_format, "name", kv_format) == "SCALED_FP8":
        if packed_kv is not None:
            kv = packed_kv
        kv = _unpack_scaled_fp8_kv(kv, int(v_dim), q.shape[-1] - int(v_dim))
    kvpe = kv[cache_batch_idx, 0]
    indices = _remap_block_cyclic_sparse_indices(
        indices,
        kvpe.shape[0],
        block_cyclic_sp_axis=block_cyclic_sp_axis,
        block_cyclic_chunk_local=block_cyclic_chunk_local,
        block_cyclic_cache_tp_sharded=block_cyclic_cache_tp_sharded,
        mesh_shape=mesh_shape,
    )
    if attention_sink is not None and attention_sink.shape[-1] == q.shape[1]:
        attention_sink = attention_sink.permute(0, 3, 1, 2)
    return sparse_mla(q, kvpe, indices.to(torch.int64), scale, v_dim, attention_sink).to(torch.bfloat16)


def sparse_attention_ref_msa(
    q, k, v, indices, scale, *, blk_kv=BLK_KV, causal=False, chunk_start_idx=0, q_positions=None
):
    """MSA block-sparse reference: attend the selected blocks, softmax, then PV with separate V.

        q       [B, H, S, d]            (post-rope, post-qk-norm — done upstream)
        k, v    [B, n_kv, T, d]         (separate tensors; T % blk_kv == 0)
        indices [B, n_kv, S, topk]      block-ids per (group, query); SENTINEL (-1) = masked, contiguous tail
        -> out  [B, H, S, v_dim]        (v_dim = v.shape[-1])

    `causal=True` enables a token-level causality — required for correctness on the diagonal block,
    whose selected tokens after the query position are future and must not be attended. Query row s sits at
    global position chunk_start_idx + s, or q_positions[s] when given ([S] ints; e.g. the rotated rows a
    device holds after a mid-slab chunk start).

    Query heads sharing a KV head also share that KV head's block selection. All-masked rows return 0.
    """
    import torch

    B, H, S, _ = q.shape
    n_kv, T = k.shape[1], k.shape[2]
    topk = indices.shape[-1]
    G = H // n_kv
    nblk = T // blk_kv
    assert T % blk_kv == 0 and H % n_kv == 0

    qf, kf, vf = q.float(), k.float(), v.float()
    v_dim = vf.shape[-1]

    # block_mask[b, g, s, blk] — set True only for valid (non-sentinel) selected blocks (flat index_put so a
    # sentinel clamped to block 0 can never overwrite a genuinely-selected block 0).
    block_mask = torch.zeros(B, n_kv, S, nblk, dtype=torch.bool)
    # Host references use signed -1. Comparison mode keeps the uint32 0xFFFFFFFF bits.
    indices = indices.to(torch.int64)
    valid = (indices >= 0) & (indices != MASKED_INDEX)
    idx_safe = torch.where(valid, indices, torch.zeros_like(indices))
    flat_mask = block_mask.view(-1, nblk)
    flat_valid = valid.reshape(-1, topk)
    flat_idx = idx_safe.reshape(-1, topk)
    row = torch.arange(flat_mask.shape[0]).unsqueeze(1)
    flat_mask[row.expand_as(flat_idx)[flat_valid], flat_idx[flat_valid]] = True

    token_mask = block_mask.repeat_interleave(blk_kv, dim=3)  # [B,n_kv,S,T]
    token_mask = token_mask.repeat_interleave(G, dim=1)  # [B,H,S,T]
    kf = kf.repeat_interleave(G, dim=1)  # [B,H,T,d]
    vf = vf.repeat_interleave(G, dim=1)  # [B,H,T,d]

    scores = torch.einsum("bhsd,bhtd->bhst", qf * scale, kf)  # [B,H,S,T]
    scores = scores.masked_fill(~token_mask, float("-inf"))
    if causal:
        # Strictly-future keys (only ever inside the diagonal block; past blocks are all <= query pos).
        q_pos = torch.arange(S) + chunk_start_idx if q_positions is None else torch.as_tensor(q_positions)
        kv_pos = torch.arange(T).view(1, 1, 1, T)
        scores = scores.masked_fill(kv_pos > q_pos.view(1, 1, S, 1), float("-inf"))

    row_has_value = (scores > float("-inf")).any(dim=-1, keepdim=True)
    scores = torch.where(row_has_value, scores, torch.zeros_like(scores))
    attn = torch.where(row_has_value, scores.softmax(dim=-1, dtype=torch.float32), torch.zeros_like(scores))
    return torch.einsum("bhst,bhtd->bhsd", attn, vf[..., :v_dim])  # [B,H,S,v_dim]


def sparse_sdpa_msa_golden(
    q,
    k,
    v,
    indices,
    *,
    scale=None,
    block_size=BLK_KV,
    cache_batch_idx=None,
    chunk_start_idx=None,
    **_,
):
    import torch

    scale = q.shape[-1] ** -0.5 if scale is None else scale
    cache_batch_idx = int(_scalar(cache_batch_idx, 0))
    return sparse_attention_ref_msa(
        q,
        k[cache_batch_idx : cache_batch_idx + 1],
        v[cache_batch_idx : cache_batch_idx + 1],
        indices.to(torch.int64),
        scale,
        blk_kv=block_size,
        causal=chunk_start_idx is not None,
        chunk_start_idx=int(_scalar(chunk_start_idx, 0)),
    )


def torch_sdpa_reference(q, k, v, is_causal=False, attention_sink=None):
    """
    Memory-efficient PyTorch reference for ring joint attention.

    Chunks over heads and the combined Q sequence so the [B, H, Sq, Sk]
    attention matrix never materializes at full size — CPU SDPA's math
    kernel otherwise allocates it in fp32 and OOMs on long sequences.
    """
    import torch

    SEQ_CHUNK = 4096
    HEAD_CHUNK = 16

    B, H, total_seq, _ = q.shape
    Dv = v.shape[-1]

    def take_heads(t, h_start, h_end):
        if t.shape[1] == H:
            return t[:, h_start:h_end]
        assert H % t.shape[1] == 0, f"Q heads must be divisible by KV heads, got H={H}, KV={t.shape[1]}"
        heads_per_kv = H // t.shape[1]
        kv_indices = torch.arange(h_start, h_end, device=t.device) // heads_per_kv
        return t[:, kv_indices]

    if attention_sink is not None:
        # Unlike PyTorch SDPA, the virtual sink key has no V row. Compute the
        # sink-aware softmax explicitly, using compact blocks to keep the
        # full-causal M3 reference bounded in host memory.
        SEQ_CHUNK = 512
        HEAD_CHUNK = 4
        scale = q.shape[-1] ** -0.5
        attn_out = torch.empty(B, H, total_seq, Dv, dtype=q.dtype)
        for h_start in range(0, H, HEAD_CHUNK):
            h_end = min(h_start + HEAD_CHUNK, H)
            q_heads = q[:, h_start:h_end]
            k_heads = take_heads(k, h_start, h_end)
            v_heads = take_heads(v, h_start, h_end)
            sink_scores = attention_sink[:, h_start:h_end].float() * scale
            for seq_start in range(0, total_seq, SEQ_CHUNK):
                seq_end = min(seq_start + SEQ_CHUNK, total_seq)
                k_end = seq_end if is_causal else k.shape[2]
                scores = (
                    q_heads[:, :, seq_start:seq_end].float() @ k_heads[:, :, :k_end].transpose(-2, -1).float()
                ) * scale
                if is_causal:
                    q_pos = torch.arange(seq_start, seq_end, device=q.device).unsqueeze(1)
                    k_pos = torch.arange(seq_end, device=q.device).unsqueeze(0)
                    scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
                expanded_sink = sink_scores.expand(B, h_end - h_start, seq_end - seq_start, 1)
                weights = torch.softmax(torch.cat([scores, expanded_sink], dim=-1), dim=-1)[..., :-1]
                attn_out[:, h_start:h_end, seq_start:seq_end] = (weights @ v_heads[:, :, :k_end].float()).to(q.dtype)
    elif total_seq <= SEQ_CHUNK and H <= HEAD_CHUNK:
        attn_out = torch.nn.functional.scaled_dot_product_attention(
            q,
            take_heads(k, 0, H),
            take_heads(v, 0, H),
            is_causal=is_causal,
        )
    else:
        attn_out = torch.empty(B, H, total_seq, Dv, dtype=q.dtype)
        for h_start in range(0, H, HEAD_CHUNK):
            h_end = min(h_start + HEAD_CHUNK, H)
            q_heads = q[:, h_start:h_end]
            k_heads = take_heads(k, h_start, h_end)
            v_heads = take_heads(v, h_start, h_end)
            for seq_start in range(0, total_seq, SEQ_CHUNK):
                seq_end = min(seq_start + SEQ_CHUNK, total_seq)
                q_chunk = q_heads[:, :, seq_start:seq_end]
                if is_causal:
                    q_pos = torch.arange(seq_start, seq_end).unsqueeze(1)
                    k_pos = torch.arange(seq_end).unsqueeze(0)
                    mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
                    out = torch.nn.functional.scaled_dot_product_attention(
                        q_chunk,
                        k_heads[:, :, :seq_end],
                        v_heads[:, :, :seq_end],
                        attn_mask=mask,
                    )
                else:
                    out = torch.nn.functional.scaled_dot_product_attention(q_chunk, k_heads, v_heads)
                attn_out[:, h_start:h_end, seq_start:seq_end] = out

    return attn_out


def torch_sdpa(q, k, v, joint_q, joint_k, joint_v, num_devices):
    """Ring-merge reference migrated from ``test_ring_joint_attention.py``."""
    import torch

    scale = k.size(-1) ** -0.5
    seq_len = k.size(2)
    slice_seq_len = seq_len // num_devices
    out = None
    lse = None
    lse_list = []
    Q = torch.cat([q, joint_q], dim=2)
    for ring_id in range(num_devices):
        k_slice = k[:, :, ring_id * slice_seq_len : (ring_id + 1) * slice_seq_len, :]
        v_slice = v[:, :, ring_id * slice_seq_len : (ring_id + 1) * slice_seq_len, :]
        if ring_id == num_devices - 1:
            k_slice = torch.cat([k_slice, joint_k], dim=2)
            v_slice = torch.cat([v_slice, joint_v], dim=2)
        attn_weights = torch.matmul(Q, k_slice.transpose(-2, -1)) * scale
        cur_max, _ = torch.max(attn_weights, dim=-1, keepdim=True)
        attn_weights = torch.exp(attn_weights - cur_max)
        cur_sum = torch.sum(attn_weights, dim=-1, keepdim=True)
        cur_out = torch.matmul(attn_weights, v_slice) / cur_sum
        cur_lse = cur_max + torch.log(cur_sum)
        if ring_id == 0:
            out = cur_out
            lse = cur_lse
        else:
            sig = torch.nn.functional.sigmoid(cur_lse - lse)
            out = out - sig * (out - cur_out)
            lse = lse - torch.nn.functional.logsigmoid(lse - cur_lse)
        lse_list.append(lse)
    return out, lse_list


def _ring_runtime_cache_selection(
    input_tensor_k,
    input_tensor_v,
    input_tensor_q,
    *,
    kv_cache_batch_idx,
    kv_actual_isl,
    slot_id,
    kv_actual_isl_tensor,
    kv_cache_num_layers,
    kv_cache_layer_idx,
):
    metadata_supplied = slot_id is not None or kv_actual_isl_tensor is not None
    if metadata_supplied and (slot_id is None or kv_actual_isl_tensor is None):
        raise ValueError("slot_id and kv_actual_isl_tensor must be supplied together")
    if metadata_supplied and (kv_cache_batch_idx is not None or kv_actual_isl is not None):
        raise ValueError(
            "slot_id/kv_actual_isl_tensor replace kv_cache_batch_idx/kv_actual_isl; pass one form, not both"
        )

    if metadata_supplied:
        num_layers = int(_scalar(kv_cache_num_layers, 1))
        layer_idx = int(_scalar(kv_cache_layer_idx, 0))
        if num_layers <= 0 or not 0 <= layer_idx < num_layers:
            raise ValueError(f"Invalid cache layer {layer_idx} for {num_layers} layers")
        cache_batch_idx = int(_scalar(slot_id, 0)) * num_layers + layer_idx
        actual_kv_length = int(_scalar(kv_actual_isl_tensor, 0))
    else:
        cache_batch_idx = int(_scalar(kv_cache_batch_idx, 0))
        actual_kv_length = None if kv_actual_isl is None else int(_scalar(kv_actual_isl))

    indexed_cache = metadata_supplied or kv_cache_batch_idx is not None
    if indexed_cache or input_tensor_k.shape[0] != input_tensor_q.shape[0]:
        if not 0 <= cache_batch_idx < input_tensor_k.shape[0]:
            raise ValueError(
                f"KV cache batch index {cache_batch_idx} is outside cache batch size {input_tensor_k.shape[0]}"
            )
        input_tensor_k = input_tensor_k[cache_batch_idx : cache_batch_idx + 1]
        input_tensor_v = input_tensor_v[cache_batch_idx : cache_batch_idx + 1]

    return input_tensor_k, input_tensor_v, actual_kv_length


def _ring_attention_with_lse(
    query,
    key,
    value,
    *,
    is_causal,
    scale,
    attention_sink,
    sliding_window_size,
    query_start,
):
    import torch

    num_query_heads = query.shape[1]
    key = _repeat_kv_heads(key, num_query_heads)
    value = _repeat_kv_heads(value, num_query_heads)
    query_length = query.shape[-2]
    key_length = key.shape[-2]
    scale = query.shape[-1] ** -0.5 if scale is None else scale

    scores = torch.matmul(query.float(), key.transpose(-2, -1).float()) * scale
    if is_causal or sliding_window_size is not None:
        mask = _window_mask(
            query_length,
            key_length,
            is_causal=is_causal,
            sliding_window_size=sliding_window_size,
            query_start=query_start,
            device=query.device,
        )
        scores = scores.masked_fill(~mask.reshape(1, 1, query_length, key_length), float("-inf"))

    logits = scores
    if attention_sink is not None:
        sink = attention_sink.float()
        if sink.ndim == 1:
            sink = sink.reshape(1, -1, 1, 1)
        elif sink.shape[-1] == num_query_heads and sink.shape[1] != num_query_heads:
            sink = sink.permute(0, 3, 1, 2)
        sink = sink.expand(scores.shape[0], num_query_heads, query_length, 1) * scale
        logits = torch.cat([scores, sink], dim=-1)

    probabilities = torch.softmax(logits, dim=-1)[..., :key_length]
    output = torch.matmul(probabilities, value.float()).to(query.dtype)
    return output, torch.logsumexp(logits, dim=-1, keepdim=True)


def _ring_stats_scratch(input_tensor_q, joint_tensor_q=None):
    """Return a shape-correct placeholder for the device's private running-max/running-sum scratch output."""
    tile_width = 32
    padded_query_length = math.ceil(input_tensor_q.shape[-2] / tile_width) * tile_width
    padded_joint_length = (
        math.ceil(joint_tensor_q.shape[-2] / tile_width) * tile_width if joint_tensor_q is not None else 0
    )
    stats = input_tensor_q.new_zeros((*input_tensor_q.shape[:2], 2 * (padded_query_length + padded_joint_length), 1))
    return set_golden_comparison_config(stats, method="skip", scope="all")


def _circular_cache_in_logical_order(cache, *, chunk_length, query_start, is_causal, sliding_window_size):
    """Unroll a circular KV cache of chunk-sized slabs, where chunk group g lives in slab g % num_slabs.
    Evicted groups become zeros, so the attention window must not reach them.
    """

    if query_start is None or sliding_window_size is None:
        raise ValueError("circular_kv_cache requires kv_actual_isl and sliding_window_size")
    capacity = cache.shape[-2]
    if capacity % chunk_length:
        raise ValueError(f"Circular cache length {capacity} is not a multiple of the chunk length {chunk_length}")
    num_slabs = capacity // chunk_length
    num_groups = math.ceil((query_start + chunk_length) / chunk_length)
    first_resident_group = max(0, num_groups - num_slabs)
    window = int(sliding_window_size)
    earliest_attended_key = query_start - (window - 1 if is_causal else window // 2)
    if earliest_attended_key < first_resident_group * chunk_length:
        raise ValueError(
            f"The sliding window reaches key {earliest_attended_key}, which the circular cache already evicted"
        )

    logical = cache.new_zeros((*cache.shape[:-2], num_groups * chunk_length, cache.shape[-1]))
    for group in range(first_resident_group, num_groups):
        slab = group % num_slabs
        logical[..., group * chunk_length : (group + 1) * chunk_length, :] = cache[
            ..., slab * chunk_length : (slab + 1) * chunk_length, :
        ]
    return logical


def _ring_joint_golden(
    input_tensor_q,
    input_tensor_k,
    input_tensor_v,
    joint_tensor_q=None,
    joint_tensor_k=None,
    joint_tensor_v=None,
    *,
    joint_strategy="rear",
    logical_n=None,
    logical_l=0,
    is_causal=False,
    scale=None,
    attention_sink=None,
    sliding_window_size=None,
    kv_cache_batch_idx=None,
    kv_actual_isl=None,
    is_cross=False,
    circular_kv_cache=False,
    slot_id=None,
    kv_actual_isl_tensor=None,
    kv_cache_num_layers=None,
    kv_cache_layer_idx=None,
    output_concat_heads=False,
    v_heads_in_row=False,
    **_execution_options,
):
    import torch

    if joint_strategy != "rear":
        raise ValueError(f"Only joint_strategy='rear' is supported, got {joint_strategy!r}")
    if is_cross and is_causal:
        raise ValueError("is_cross=True requires non-causal attention")
    if v_heads_in_row:  # [B, 1, N, NH * DH] -> [B, NH, N, DH]
        batch, _, length, width = input_tensor_v.shape
        num_heads = input_tensor_k.shape[1]
        input_tensor_v = input_tensor_v.reshape(batch, length, num_heads, width // num_heads).transpose(1, 2)

    stats = _ring_stats_scratch(input_tensor_q, joint_tensor_q)
    input_tensor_k, input_tensor_v, actual_kv_length = _ring_runtime_cache_selection(
        input_tensor_k,
        input_tensor_v,
        input_tensor_q,
        kv_cache_batch_idx=kv_cache_batch_idx,
        kv_actual_isl=kv_actual_isl,
        slot_id=slot_id,
        kv_actual_isl_tensor=kv_actual_isl_tensor,
        kv_cache_num_layers=kv_cache_num_layers,
        kv_cache_layer_idx=kv_cache_layer_idx,
    )
    if circular_kv_cache:
        input_tensor_k, input_tensor_v = (
            _circular_cache_in_logical_order(
                cache,
                chunk_length=input_tensor_q.shape[-2],
                query_start=actual_kv_length,
                is_causal=is_causal,
                sliding_window_size=sliding_window_size,
            )
            for cache in (input_tensor_k, input_tensor_v)
        )

    logical_n = int(_scalar(logical_n, input_tensor_k.shape[-2]))
    if logical_n < 0:
        raise ValueError(f"logical_n must be non-negative, got {logical_n}")
    input_tensor_k = input_tensor_k[..., :logical_n, :]
    input_tensor_v = input_tensor_v[..., :logical_n, :]
    input_length = input_tensor_q.shape[-2]
    has_joint = joint_tensor_q is not None and joint_tensor_q.shape[-2] > 0
    if has_joint:
        logical_l = int(_scalar(logical_l, joint_tensor_q.shape[-2])) or joint_tensor_q.shape[-2]
        joint_tensor_q = joint_tensor_q[..., :logical_l, :]
        joint_tensor_k = joint_tensor_k[..., :logical_l, :]
        joint_tensor_v = joint_tensor_v[..., :logical_l, :]
        query = torch.cat([input_tensor_q, joint_tensor_q], dim=-2)
        key = torch.cat([input_tensor_k, joint_tensor_k], dim=-2)
        value = torch.cat([input_tensor_v, joint_tensor_v], dim=-2)
    else:
        query, key, value = input_tensor_q, input_tensor_k, input_tensor_v

    query_start = actual_kv_length
    if query_start is not None and query_start + input_length > logical_n:
        raise ValueError(
            f"kv_actual_isl ({query_start}) plus query length ({input_length}) exceeds logical_n ({logical_n})"
        )
    if has_joint and query_start is not None:
        raise NotImplementedError("kv_actual_isl with joint tensors is not modeled by the ring golden")

    output, _ = _ring_attention_with_lse(
        query,
        key,
        value,
        is_causal=is_causal,
        scale=scale,
        attention_sink=attention_sink,
        sliding_window_size=sliding_window_size,
        query_start=query_start,
    )
    joint_output = output[..., input_length:, :] if has_joint else output[..., :0, :]
    output = output[..., :input_length, :]
    if output_concat_heads:  # [B, NH, N, DH] -> [B, 1, N, NH * DH]
        output = output.transpose(1, 2).reshape(output.shape[0], 1, input_length, -1)
    return output, joint_output, stats


def ring_joint_scaled_dot_product_attention_golden(*args, **kwargs):
    return _ring_joint_golden(*args, **kwargs)


def exp_ring_joint_scaled_dot_product_attention_golden(*args, **kwargs):
    return _ring_joint_golden(*args, **kwargs)


def _ring_mla_split_kv_global_order(input_tensor_kv, query_length, kv_sources):
    """Reorder a split-KV cache from source-major shard order into global sequence order.

    Split KV stores global region g, of query_length // kv_sources rows, on source g % kv_sources
    at local row (g // kv_sources) * region. Composed shards hold whole sources back to back.
    """
    import torch

    if query_length % kv_sources != 0:
        raise ValueError(f"Split-KV query length {query_length} is not divisible by {kv_sources} KV sources")
    region = query_length // kv_sources
    rows = input_tensor_kv.shape[-2]
    if rows % kv_sources != 0 or (rows // kv_sources) % region != 0:
        raise ValueError(f"Split-KV cache of {rows} rows is not {kv_sources} sources of whole {region}-row regions")
    source_rows = rows // kv_sources
    regions = torch.arange(rows // region)
    starts = (regions % kv_sources) * source_rows + (regions // kv_sources) * region
    index = (starts.unsqueeze(1) + torch.arange(region)).reshape(-1).to(input_tensor_kv.device)
    return input_tensor_kv.index_select(-2, index)


def ring_mla_golden(
    input_tensor_q,
    input_tensor_kv,
    *,
    head_dim_v,
    logical_n,
    scale=None,
    kv_cache_batch_idx=None,
    kv_actual_isl=None,
    slot_id=None,
    kv_actual_isl_tensor=None,
    kv_cache_num_layers=None,
    kv_cache_layer_idx=None,
    _ttnn_ring_mla_kv_sources=None,
    **_,
):
    # Split KV: Q composes to the whole chunk in sequence order, while KV composes source-major.
    if _ttnn_ring_mla_kv_sources is not None:
        input_tensor_kv = _ring_mla_split_kv_global_order(
            input_tensor_kv, input_tensor_q.shape[-2], int(_ttnn_ring_mla_kv_sources)
        )
    input_tensor_kv, _, actual_kv_length = _ring_runtime_cache_selection(
        input_tensor_kv,
        input_tensor_kv,
        input_tensor_q,
        kv_cache_batch_idx=kv_cache_batch_idx,
        kv_actual_isl=kv_actual_isl,
        slot_id=slot_id,
        kv_actual_isl_tensor=kv_actual_isl_tensor,
        kv_cache_num_layers=kv_cache_num_layers,
        kv_cache_layer_idx=kv_cache_layer_idx,
    )
    query_length = input_tensor_q.shape[-2]
    if actual_kv_length is not None:
        inferred = actual_kv_length + query_length
        logical_n = int(_scalar(logical_n, inferred))
        # A host logical_n that still names the allocated capacity includes the unread tail.
        if logical_n > inferred:
            logical_n = inferred
        if actual_kv_length + query_length > logical_n:
            raise ValueError(
                f"kv_actual_isl ({actual_kv_length}) plus query length ({query_length}) exceeds logical_n ({logical_n})"
            )
    else:
        logical_n = int(_scalar(logical_n, input_tensor_kv.shape[-2]))
    key = input_tensor_kv[..., :logical_n, :]
    value = key[..., : int(head_dim_v)]
    output = _scaled_attention(
        input_tensor_q,
        key,
        value,
        is_causal=True,
        scale=scale,
        query_start=actual_kv_length,
    )
    return output, _ring_stats_scratch(input_tensor_q)


def ring_distributed_scaled_dot_product_attention_golden(
    input_tensor_q,
    input_tensor_k,
    input_tensor_v,
    ring_size,
    ring_id=None,
    *,
    scale=None,
    page_table=None,
    chunk_start_idx=None,
    **_,
):
    """Return the early/late query chunks assigned to one ring rank."""
    import torch

    if page_table is not None:
        input_tensor_k = _paged_to_contiguous(input_tensor_k, page_table)
        input_tensor_v = _paged_to_contiguous(input_tensor_v, page_table)
    query_start = int(_scalar(chunk_start_idx, 0))
    key_length = min(input_tensor_k.shape[-2], query_start + input_tensor_q.shape[-2])
    output = _scaled_attention(
        input_tensor_q,
        input_tensor_k[..., :key_length, :],
        input_tensor_v[..., :key_length, :],
        is_causal=True,
        scale=scale,
        query_start=query_start,
    )
    ring_id = int(_scalar(ring_id, 0))
    chunk_size = output.shape[-2] // (2 * int(ring_size))
    first_chunk = output[..., ring_id * chunk_size : (ring_id + 1) * chunk_size, :]
    second_chunk_id = 2 * int(ring_size) - 1 - ring_id
    second_chunk = output[..., second_chunk_id * chunk_size : (second_chunk_id + 1) * chunk_size, :]
    return torch.cat([first_chunk, second_chunk], dim=-2)


# Pure-torch implementations of the gated delta rule.
#
# Extracted from FLA (Flash Linear Attention) library:
#   https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/naive.py
#
# These are reference implementations with no CUDA/Triton dependencies.
# They serve as the mathematical specification for TTNN conversion.
#
# Tensor layout convention (FLA style):
#   q, k: [B, T, H, K]   (batch, time, heads, key_dim)
#   v:    [B, T, H, V]   (batch, time, heads, value_dim)
#   beta: [B, T, H]      (batch, time, heads)
#   g:    [B, T, H]      (batch, time, heads) -- log-space decay
#   state:[B, H, K, V]   (batch, heads, key_dim, value_dim)


def l2_norm(x, dim: int = -1, eps: float = 1e-6):
    """L2 normalization along a given dimension."""
    import torch

    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def recurrent_gated_delta_rule(
    q,
    k,
    v,
    beta,
    g,
    scale: float | None = None,
    initial_state=None,
    output_final_state: bool = False,
    use_qk_l2norm: bool = False,
    *,
    output_per_token_state: bool = False,
    dtype=None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Token-by-token recurrent gated delta rule (FLA's naive_recurrent_gated_delta_rule, same argument order).
    Used for decode (T = 1) and speculative verify (T = K + 1).

    For each timestep t:
      1. Decay the state:  h = h * exp(g_t)      (g_t a scalar per head, or a vector over K when g has rank 4: KDA)
      2. Read from state:  v_read = sum_k(h * k_t)
      3. Compute delta:    delta = (v_t - v_read) * beta_t
      4. Write to state:   h = h + outer(k_t, delta)
      5. Query state:      o_t = h @ q_t          (the post-update state)

    Args:
        q: [B, T, H, K] query; H may divide HV (GQA: value head hv reads key head hv // (HV // H))
        k: [B, T, H, K] key
        v: [B, T, HV, V] value
        beta: [B, T, HV] write strength (sigmoid output)
        g: [B, T, HV] log-space decay gate, or [B, T, HV, K] per-key log decays (KDA)
        scale: query scale, defaults to 1/sqrt(K); applied after the optional L2 norm
        initial_state: [B, HV, K, V] previous recurrent state
        output_final_state: whether to return the final state
        use_qk_l2norm: apply l2_norm (eps 1e-6 inside the root) to q and k, in the compute dtype
        output_per_token_state: return the state after every token, [B, T, HV, K, V], instead of the final state
        dtype: compute dtype, torch.float32 by default (torch.float64 for a high-precision reference)

    Returns:
        output: [B, T, HV, V]
        state: [B, HV, K, V] (output_final_state), [B, T, HV, K, V] (output_per_token_state), else None
    """
    import torch

    dtype = torch.float32 if dtype is None else dtype
    if use_qk_l2norm:
        q = l2_norm(q.to(dtype), dim=-1)
        k = l2_norm(k.to(dtype), dim=-1)
    num_value_heads = v.shape[2]
    if q.shape[2] != num_value_heads:
        groups = num_value_heads // q.shape[2]
        q = q.repeat_interleave(groups, dim=2)
        k = k.repeat_interleave(groups, dim=2)

    # Transpose to [B, H, T, ...] for head-first processing
    q, k, v, beta, g = [x.transpose(1, 2).contiguous().to(dtype) for x in (q, k, v, beta, g)]

    B, H, T, K = k.shape
    V = v.shape[-1]

    if scale is None:
        scale = K**-0.5
    q = q * scale

    o = torch.zeros(B, H, T, V, device=v.device, dtype=dtype)
    h = torch.zeros(B, H, K, V, device=v.device, dtype=dtype)
    if initial_state is not None:
        h = initial_state.to(dtype)
    states = torch.zeros(B, T, H, K, V, device=v.device, dtype=dtype) if output_per_token_state else None
    per_key_decay = g.dim() == 4  # [B, H, T, K]

    for i in range(T):
        b_q = q[:, :, i]  # [B, H, K]
        b_k = k[:, :, i]  # [B, H, K]
        b_v = v[:, :, i].clone()  # [B, H, V]
        b_beta = beta[:, :, i]  # [B, H]

        # 1. Decay the state
        decay = g[:, :, i].exp()
        h = h.clone() * (decay[..., :, None] if per_key_decay else decay[..., None, None])

        # 2. Read from state: contract over K dimension
        b_v = b_v - (h.clone() * b_k[..., None]).sum(-2)

        # 3. Scale by beta (write strength)
        b_v = b_v * b_beta[..., None]

        # 4. Write to state via outer product
        h = h.clone() + b_k.unsqueeze(-1) * b_v.unsqueeze(-2)

        # 5. Query the state
        o[:, :, i] = torch.einsum("bhd,bhdm->bhm", b_q, h)
        if states is not None:
            states[:, i] = h

    if output_per_token_state:
        state = states
    elif output_final_state:
        state = h
    else:
        state = None

    # Transpose back to [B, T, H, V]
    o = o.transpose(1, 2).contiguous()
    return o, state


def chunk_gated_delta_rule(
    q,
    k,
    v,
    g,
    beta,
    chunk_size: int = 64,
    scale: float | None = None,
    initial_state=None,
    output_final_state: bool = False,
    use_qk_l2norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Chunked gated delta rule. Used for prefill (processing full sequences).

    Processes the sequence in chunks of `chunk_size` tokens.
    Within each chunk, uses matrix operations for parallelism.
    Across chunks, propagates the recurrent state sequentially.

    Args:
        q: [B, T, H, K] query
        k: [B, T, H, K] key
        v: [B, T, H, V] value
        g: [B, T, H] log-space decay gate
        beta: [B, T, H] write strength (sigmoid output)
        chunk_size: number of tokens per chunk
        scale: attention scale factor, defaults to 1/sqrt(K)
        initial_state: [B, H, K, V] previous recurrent state
        output_final_state: whether to return the final state
        use_qk_l2norm: apply L2 normalization to q, k

    Returns:
        output: [B, T, H, V]
        final_state: [B, H, K, V] or None
    """
    import torch

    if use_qk_l2norm:
        q = l2_norm(q, dim=-1)
        k = l2_norm(k, dim=-1)

    if scale is None:
        scale = q.shape[-1] ** -0.5

    # Transpose to [B, H, T, D]
    q, k, v, beta, g = [x.transpose(1, 2).contiguous().to(torch.float32) for x in (q, k, v, beta, g)]

    T = q.shape[-2]
    pad_len = (chunk_size - (T % chunk_size)) % chunk_size
    if pad_len > 0:
        q = torch.nn.functional.pad(q, (0, 0, 0, pad_len))
        k = torch.nn.functional.pad(k, (0, 0, 0, pad_len))
        v = torch.nn.functional.pad(v, (0, 0, 0, pad_len))
        beta = torch.nn.functional.pad(beta, (0, pad_len))
        g = torch.nn.functional.pad(g, (0, pad_len))

    B, H, L, K = q.shape
    V = v.shape[-1]
    q = q * scale
    v_beta = v * beta[..., None]
    k_beta = k * beta[..., None]

    # Upper triangular mask for causal masking within chunks
    mask_upper = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=0)

    # Reshape into chunks: [B, H, num_chunks, chunk_size, D]
    def to_chunks(x):
        return x.reshape(B, H, -1, chunk_size, x.shape[-1])

    q_c = to_chunks(q)
    k_c = to_chunks(k)
    v_c = to_chunks(v)
    k_beta_c = to_chunks(k_beta)
    v_beta_c = to_chunks(v_beta)

    # Cumulative decay within each chunk
    g_c = g.reshape(B, H, -1, chunk_size)
    decay = g_c.cumsum(dim=-1)
    decay_exp = decay.exp()[..., None]

    # Intra-chunk decay mask: L_mask[i,j] = exp(cumsum_g[i] - cumsum_g[j]) for j <= i
    L_mask = (decay.unsqueeze(-1) - decay.unsqueeze(-2)).tril().exp().tril()

    # Woodbury identity: resolve intra-chunk dependencies
    attn = -((k_beta_c @ k_c.transpose(-1, -2)) * L_mask).masked_fill(mask_upper, 0)
    for i in range(1, chunk_size):
        attn[..., i, :i] = attn[..., i, :i].clone() + (attn[..., i, :i, None].clone() * attn[..., :i, :i].clone()).sum(
            -2
        )
    attn = attn + torch.eye(chunk_size, dtype=torch.float, device=q.device)

    # Corrected values and keys after resolving dependencies
    v_corrected = attn @ v_beta_c
    k_cumdecay = attn @ (k_beta_c * decay_exp)

    # Recurrent state propagation across chunks
    S = torch.zeros(B, H, K, V, device=q.device, dtype=q.dtype)
    if initial_state is not None:
        S = initial_state.to(torch.float32)

    num_chunks = L // chunk_size
    o = torch.zeros_like(v_corrected)
    mask_causal = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device), diagonal=1)

    for i in range(num_chunks):
        q_i = q_c[:, :, i]
        k_i = k_c[:, :, i]
        v_i = v_corrected[:, :, i]

        # Intra-chunk attention
        intra_attn = (q_i @ k_i.transpose(-1, -2) * L_mask[:, :, i]).masked_fill_(mask_causal, 0)

        # Cross-chunk: subtract state contribution from corrected values
        v_prime = k_cumdecay[:, :, i] @ S
        v_new = v_i - v_prime

        # Cross-chunk: query the state
        o_inter = (q_i * decay[:, :, i, :, None].exp()) @ S

        # Combine intra-chunk attention + cross-chunk state
        o[:, :, i] = o_inter + intra_attn @ v_new

        # Update state for next chunk
        S = (
            S * decay[:, :, i, -1, None, None].exp()
            + (k_i * (decay[:, :, i, -1, None] - decay[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    final_state = S if output_final_state else None

    # Reshape back, un-pad, transpose to [B, T, H, V]
    o = o.reshape(B, H, -1, V)[:, :, :T]
    o = o.transpose(1, 2).contiguous()
    return o, final_state


def chunk_gated_delta_rule_golden(
    q,
    k,
    v,
    g,
    beta,
    *,
    scale=None,
    initial_state=None,
    output_final_state=False,
    chunk_size=64,
    use_qk_l2norm=False,
    output_head_major=False,
    num_key_heads=None,  # flat-q/k head count for the device op; the golden only takes rank-4 inputs, so ignored
    **_,
):
    num_value_heads = v.shape[2]
    if q.shape[2] != num_value_heads:
        q = _repeat_kv_heads(q.transpose(1, 2), num_value_heads).transpose(1, 2)
        k = _repeat_kv_heads(k.transpose(1, 2), num_value_heads).transpose(1, 2)
    output, final_state = chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        chunk_size=chunk_size,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm=use_qk_l2norm,
    )
    if output_head_major:
        output = output.permute(0, 2, 1, 3).reshape(-1, output.shape[1], output.shape[-1])
    return output, final_state


def fused_recurrent_gated_delta_rule_golden(
    q,
    k,
    v,
    g,
    beta,
    *,
    scale=None,
    initial_state=None,
    inplace_final_state=False,
    output_final_state=False,
    output_per_token_state=False,
    use_qk_l2norm_in_kernel=False,
    output_tensor=None,
    use_qk_l2norm=False,
    **_,
):
    """Golden of ttnn.transformer.fused_recurrent_gated_delta_rule: the op's argument order (q, k, v, g, beta) over the
    FLA-ordered recurrence (q, k, v, beta, g), with the served contract in torch:
    - use_qk_l2norm_in_kernel (the old use_qk_l2norm is accepted as an alias): q and k normalised over K with eps
      inside the root, then scale;
    - initial_state [Bs, HV, K, V] with Bs >= B: rows [0:B] are the batch's states (the leading-row form);
    - inplace_final_state: returns initial_state with rows [0:B] replaced by the final state, the other rows
      untouched;
    - output_tensor is the caller's buffer on device and does not change the values, so it is ignored here.
    Returns (o, state); state is None unless a state output is requested or the state is updated in place."""
    import torch

    B = q.shape[0]
    s0 = None
    if initial_state is not None:
        s0 = initial_state[:B] if initial_state.shape[0] != B else initial_state
    want_state = output_final_state or output_per_token_state or inplace_final_state
    o, state = recurrent_gated_delta_rule(
        q,
        k,
        v,
        beta,
        g,
        scale=scale,
        initial_state=s0,
        output_final_state=want_state,
        use_qk_l2norm=use_qk_l2norm_in_kernel or use_qk_l2norm,
        output_per_token_state=output_per_token_state,
    )
    if inplace_final_state:
        pool = initial_state.detach().clone().to(torch.float32)
        pool[:B] = state.to(torch.float32)
        return o, pool
    return o, (state if (output_final_state or output_per_token_state) else None)


def _fused_recurrent_gdn_time_ns(heads, kt, vt, tokens, nv, cores, units_on_core):
    """The op's cost model, in the op's integer arithmetic: the program's device time in ns (see
    fused_recurrent_gated_delta_rule.cpp)."""
    vs = vt // nv
    first = 4000 + 3150 * vs - 100 * vs * vs
    later_token = 2950 + 1420 * vs
    later_unit = 3000 + 1100 * vs
    state_tiles = heads * kt * vt
    core = (
        first
        + (tokens - 1) * later_token
        + (units_on_core - 1) * (later_unit + (tokens - 1) * later_token)
        + state_tiles * 25 // 2
        + 75 * cores
    )
    return min(max(core, 2000 + state_tiles * 25), 2**64 - 1)  # saturates, as the op's uint64


def _fused_recurrent_gdn_unit_l1_bytes(kt, vs, s_nbuf, bf16_out, bf16_in, blk_page_bytes):
    """The L1 bytes of one unit's CBs, as the op's factory allocates them (gdn_decode_cb::unit_l1_bytes): fp32 tiles of
    4096 B (32x32) and 2048 B (16x32, 32x16), the per-token CBs double-buffered."""
    kvs = kt * vs
    return (
        2 * kt * (2048 + 2048 + 4096)  # qk16, kT16, qcol32
        + 2 * vs * 2048  # v16
        + 2 * (4096 + 2048)  # gcol32, bcol16
        + s_nbuf * kvs * 4096  # S
        + 3 * 4096  # ones32, zero32, ecol32
        + 3 * 2048  # craw16, ebc16, ncol16
        + vs * 2048  # u16
        + 2 * kvs * 4096  # s2, s3
        + 2 * vs * 2048  # out16
        + (vs * 2 * 32 if bf16_out else 0)  # obf16
        + 2 * kvs * 4096  # state_out
        + (((2 * kt + vs) * 2 + 2) * 64 if bf16_in else 0)  # raw64
        + blk_page_bytes
    )


def fused_recurrent_gated_delta_rule_geometry_golden(
    *,
    batch_size,
    num_value_heads,
    value_dim,
    grid_size,
    num_tokens=1,
    key_dim=None,
    num_slices=None,
    units_per_core=None,
    l1_size=None,
):
    """Python mirror of ttnn.transformer.fused_recurrent_gated_delta_rule_geometry: the geometry the op resolves for a
    call. grid_size is (x, y) or an object with x and y; num_slices and units_per_core are the program config's fields
    (None: the op's pick); l1_size is a core's L1 for buffers, which the pick's slices must fit (None: not checked).
    A unit is (b, hv, s): unit u = (b * HV + hv) * NV + s. The N = B * HV * NV units are balanced over the cores
    0 .. C - 1 in order, and core c is the core at (c // grid_y, c % grid_y). Returns a dict with the geometry's
    fields, core_units (the (first unit, unit count) of every core) and units (the (b, hv, s) of every unit)."""
    grid_x, grid_y = (grid_size.x, grid_size.y) if hasattr(grid_size, "x") else grid_size
    key_dim = value_dim if key_dim is None else key_dim
    if min(batch_size, num_value_heads, num_tokens, grid_x, grid_y) < 1:
        raise ValueError("the batch, the value heads, the tokens and the grid must be at least 1")
    if value_dim < 32 or value_dim % 32:
        raise ValueError(f"V must be a non-zero multiple of 32, got {value_dim}")
    if key_dim < 32 or key_dim % 32:
        raise ValueError(f"K must be a non-zero multiple of 32, got {key_dim}")
    kt, vt = key_dim // 32, value_dim // 32
    grid_cores = grid_x * grid_y
    heads = batch_size * num_value_heads
    max32 = 2**32 - 1
    if heads > max32 // 4 or grid_cores > max32:
        raise ValueError(
            f"B * HV * 4 and the grid's cores must fit 32 bits, got B {batch_size} HV {num_value_heads} "
            f"grid {grid_x}x{grid_y}"
        )
    if num_slices is not None:
        if num_slices not in (1, 2, 4):
            raise ValueError(f"num_slices must be 1, 2 or 4, got {num_slices}")
        if vt % num_slices:
            raise ValueError(f"num_slices ({num_slices}) must divide V / 32 ({vt})")
    if units_per_core is not None and units_per_core < 1:
        raise ValueError(f"units_per_core must be at least 1, got {units_per_core}")

    def cores_of(nv):
        units = heads * nv
        return -(-units // units_per_core) if units_per_core is not None else min(units, grid_cores)

    def time_of(nv, tokens):
        units, cores = heads * nv, cores_of(nv)
        return _fused_recurrent_gdn_time_ns(heads, kt, vt, tokens, nv, cores, -(-units // cores))

    def fits_l1(nv):
        # The largest buffers the call can take: a bf16 input and output, and the ring's index page.
        s_nbuf = 2 if -(-(heads * nv) // cores_of(nv)) > 1 else 1
        blk_page_bytes = -(-(heads * 4) // 64) * 64
        return (
            l1_size is None
            or _fused_recurrent_gdn_unit_l1_bytes(kt, vt // nv, s_nbuf, True, True, blk_page_bytes) <= l1_size
        )

    # The op's pick: the lowest estimate at one token among the slice counts that fit the grid and L1; a tie goes to
    # the smaller NV. When none fits L1, the most slices that fit the grid.
    nv = 1 if num_slices is None else num_slices
    if num_slices is None:
        fit_grid = [c for c in (1, 2, 4) if vt % c == 0 and cores_of(c) <= grid_cores]
        fit = [c for c in fit_grid if fits_l1(c)]
        if fit:
            nv = min(fit, key=lambda c: (time_of(c, 1), c))
        elif fit_grid:
            nv = fit_grid[-1]
    n = heads * nv
    c = cores_of(nv)
    if c > grid_cores:
        raise ValueError(
            f"units_per_core ({units_per_core}) puts {n} units on {c} cores, and the grid has {grid_cores}"
        )
    q, r = divmod(n, c)
    return {
        "num_slices": nv,
        "units_per_core": -(-n // c),
        "num_cores": c,
        "num_units": n,
        "grid_y": grid_y,
        "predicted_time_ns": time_of(nv, num_tokens),
        "core_units": [(core * q + min(core, r), q + (1 if core < r else 0)) for core in range(c)],
        "units": [(u // nv // num_value_heads, u // nv % num_value_heads, u % nv) for u in range(n)],
    }


def gated_delta_attn_seq_golden(
    L_unit,
    v_beta_sc,
    k_bd_sc,
    intra_attn,
    q_decay,
    k_decay_t,
    dl_exp,
    L_inv,
    *,
    initial_state=None,
    **_,
):
    """Reference for the low-level blocked forward-substitution/state scan.

    ``L_inv`` is supplied to the device kernel as four diagonal block inverses.
    Mathematically the two forward-substitution passes are equivalent to
    ``solve_triangular(L_unit, rhs)`` and are expressed that way here.
    """
    import torch

    del L_inv
    batch_heads, num_chunks, _, key_dim = q_decay.shape
    value_dim = v_beta_sc.shape[-1]
    state = torch.zeros(batch_heads, key_dim, value_dim, dtype=q_decay.dtype, device=q_decay.device)
    if initial_state is not None:
        state = initial_state.float()
    outputs = []
    for chunk in range(num_chunks):
        lower = L_unit[:, chunk].float()
        v_cor = torch.linalg.solve_triangular(lower, v_beta_sc[:, chunk].float(), upper=False, unitriangular=False)
        k_cum = torch.linalg.solve_triangular(lower, k_bd_sc[:, chunk].float(), upper=False, unitriangular=False)
        v_new = v_cor - k_cum @ state
        output = q_decay[:, chunk].float() @ state + intra_attn[:, chunk].float() @ v_new
        state = state * dl_exp[:, chunk].float() + k_decay_t[:, chunk].float() @ v_new
        outputs.append(output)
    return torch.stack(outputs, dim=1), state


__all__ = [
    "BLK_KV",
    "MASKED_INDEX",
    "SCALE_BLOCK_WIDTH",
    "SENTINEL",
    "chunk_gated_delta_rule",
    "chunk_gated_delta_rule_golden",
    "chunked_flash_mla_prefill_golden",
    "chunked_scaled_dot_product_attention_golden",
    "exp_ring_joint_scaled_dot_product_attention_golden",
    "flash_mla_prefill_golden",
    "flash_multi_latent_attention_decode_golden",
    "gated_delta_attn_seq_golden",
    "joint_scaled_dot_product_attention_golden",
    "l2_norm",
    "paged_flash_multi_latent_attention_decode_golden",
    "paged_scaled_dot_product_attention_decode_golden",
    "recurrent_gated_delta_rule",
    "ring_distributed_scaled_dot_product_attention_golden",
    "ring_joint_scaled_dot_product_attention_golden",
    "ring_mla_golden",
    "scaled_dot_product_attention_decode_golden",
    "scaled_dot_product_attention_golden",
    "scaled_dot_product_attention_reference",
    "scaled_dot_product_attention_reference_prefill",
    "sparse_attention_ref_msa",
    "sparse_mla",
    "sparse_sdpa_golden",
    "sparse_sdpa_msa_golden",
    "torch_sdpa",
    "torch_sdpa_reference",
]
