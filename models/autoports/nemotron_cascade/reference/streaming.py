# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Memory-bounded evaluation of the installed HF Nemotron-H blocks on CPU."""

from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import DynamicCache
from transformers.models.nemotron_h import modeling_nemotron_h as hf


def chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    z,
):
    """HF CPU SSD contraction using batched matmuls in place of broadcast products."""
    if z is not None or not dt_softplus or not return_final_states:
        raise ValueError("Expected Cascade inference with external gated normalization and cache")
    batch, length, heads, width = hidden_states.shape
    state_dim = B.shape[-1]
    # Batch elements are independent. This reference evaluates one trajectory at a time.
    if batch != 1:
        raise ValueError("Expected one trajectory")
    dt = F.softplus(dt + dt_bias).clamp(*dt_limit)
    dA = dt * A
    state = initial_states
    if state is None:
        state = hidden_states.new_zeros(batch, heads, width, state_dim)
    state = state[0]  # [head, width, state]
    parts = []
    for start in range(0, length, chunk_size):
        sl = slice(start, start + chunk_size)
        a = dA[0, sl].T
        cum = a.cumsum(-1)
        b = B[0, sl].transpose(0, 1).repeat_interleave(heads // B.shape[2], dim=0)
        c = C[0, sl].transpose(0, 1).repeat_interleave(heads // C.shape[2], dim=0)
        x = (hidden_states[0, sl] * dt[0, sl, :, None]).transpose(0, 1)
        within = torch.bmm(c, b.transpose(1, 2)) * hf.segment_sum(a).exp()
        result = torch.bmm(within, x) + torch.bmm(c, state.transpose(1, 2)) * cum.exp()[..., None]
        parts.append(result.transpose(0, 1))
        decay = (cum[:, -1:] - cum).exp()
        update = torch.bmm(x.transpose(1, 2), b * decay[..., None])
        state = state * cum[:, -1, None, None].exp() + update
    return torch.cat(parts)[None] + hidden_states * D[:, None], state[None]


def streamed_block(layer, x):
    if layer.block_type == "linear_attention":
        cache = DynamicCache(config=layer.config)
        # Scope the override to this serial CPU reference. No changes to transformers.
        with patch.object(hf, "mamba2_chunk_scan", chunk_scan):
            for part in x.split(2048):
                part.copy_(layer(part[None], past_key_values=cache)[0])
    elif layer.block_type == "full_attention":
        if len(x) > 65536:
            return grouped_attention(layer, x)
        # Force the memory-linear CPU kernel. The math backend would allocate
        # attention scores of shape [1,32,T,T], already 128 GiB at T=32768.
        with patch("transformers.integrations.sdpa_attention.use_gqa_in_sdpa", return_value=False):
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
                x.copy_(layer(x[None], is_causal=True)[0])
    else:
        for part in x.split(32768):
            part.copy_(layer(part[None])[0])
    return x


def grouped_attention(layer, x, block=8192):
    """Same causal SDPA per query-head group, bounding scratch at million-token length."""
    attn = layer.mixer
    length = len(x)
    q = x.new_empty(length, 32, 128)
    k = x.new_empty(length, 2, 128)
    v = torch.empty_like(k)
    for start in range(0, length, block):
        sl = slice(start, start + block)
        norm = layer.norm(x[sl])
        for proj, dest in ((attn.q_proj, q), (attn.k_proj, k), (attn.v_proj, v)):
            dest[sl].copy_(proj(norm).reshape_as(dest[sl]))
    # Each group of 16 queries shares one KV head. Limit temporary SDPA
    # output to 8 heads (4 GiB for 1M tokens) and reuse Q storage.
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        for start in range(0, 32, 8):
            query = q[:, start : start + 8].transpose(0, 1).unsqueeze(0)
            j = start // 16
            keys = k[:, j].contiguous().expand(1, 8, -1, -1)
            values = v[:, j].contiguous().expand(1, 8, -1, -1)
            result = F.scaled_dot_product_attention(
                query.contiguous(), keys, values, is_causal=True, scale=attn.scaling
            )
            query.copy_(result)
            del result
    for start in range(0, length, block):
        sl = slice(start, start + block)
        x[sl].add_(attn.o_proj(q[sl].flatten(1)))
    return x
