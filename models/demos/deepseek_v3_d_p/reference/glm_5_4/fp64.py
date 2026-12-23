# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Layer-major FP64 text reference. Rows are absolute positions, with batch one implicit.

Keep the 5.3 projections and 5.4 pass schedule. The BF16 simulation in SparseMLAReference
rounds writes to its persistent caches, so the golden owns its own unquantized history.
"""

import torch
import torch.nn.functional as F

from models.demos.deepseek_v3_d_p.reference.glm_5_3.block import dense_ffn, rms_norm
from models.demos.deepseek_v3_d_p.reference.glm_5_3.mtp import fused_mtp_reference
from models.demos.deepseek_v3_d_p.reference.glm_5_4.ops import MASKED_INDEX, two_bank_sparse_mla, window_indices


def rotate(x: torch.Tensor, start: int, theta: float) -> torch.Tensor:
    """Interleaved text RoPE. All sections use the same positions for text."""
    if x.dtype != torch.float64 or x.shape[-1] % 2:
        raise ValueError("RoPE requires pairs of FP64 coordinates")
    dim = x.shape[-1]
    positions = torch.arange(start, start + len(x), dtype=x.dtype)
    angles = torch.outer(positions, theta ** (-torch.arange(0, dim, 2, dtype=x.dtype) / dim))
    phase = torch.polar(torch.ones_like(angles), angles).view(len(x), *([1] * (x.ndim - 2)), -1)
    pairs = torch.view_as_complex(x.contiguous().unflatten(-1, (-1, 2)))
    return torch.view_as_real(pairs * phase).flatten(-2)


def index_topk(
    query: torch.Tensor, keys: torch.Tensor, weights: torch.Tensor, start: int, k: int, *, key_block: int = 8192
) -> torch.Tensor:
    """Merge causal top-k candidates from bounded key tiles. Break equal scores by lower position."""
    end = start + len(query)
    if not 0 <= start < end <= len(keys) or min(k, key_block) <= 0:
        raise ValueError("invalid indexer range")
    pos = torch.arange(start, end)[:, None]
    best = query.new_empty((len(query), 0))
    ids = torch.empty_like(best, dtype=torch.long)
    for lo in range(0, end, key_block):
        hi = min(end, lo + key_block)
        dots = (query @ keys[lo:hi].T).relu_()
        scores = torch.bmm(weights[:, None], dots).squeeze(1)
        candidates = torch.arange(lo, hi).expand(len(query), -1)
        scores.masked_fill_(candidates > pos, -torch.inf)
        scores, candidates = torch.cat((best, scores), 1), torch.cat((ids, candidates), 1)
        order = torch.argsort(scores, descending=True, stable=True)[:, :k]
        best, ids = scores.gather(1, order), candidates.gather(1, order)
    return ids.masked_fill_(~best.isfinite(), MASKED_INDEX)


def cache_rows(
    config, w: dict, x: torch.Tensor, start: int, *, index: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """KVPE and natural-basis index keys from normalized attention inputs."""
    c = config.kv_lora_rank
    r = config.qk_rope_head_dim
    raw = F.linear(x, w["kv_a_proj_with_mqa.weight"])
    kv = rms_norm(raw[:, :c], w["kv_a_layernorm.weight"], config.rms_norm_eps)
    kvpe = torch.cat((kv, rotate(raw[:, c:], start, config.rope_theta)), -1)
    if not index:
        return kvpe, None
    key = F.layer_norm(
        F.linear(x, w["indexer.wk.weight"]),
        (config.index_head_dim,),
        w["indexer.k_norm.weight"],
        w["indexer.k_norm_bias.weight"],
        eps=1e-6,
    )
    return kvpe, torch.cat((rotate(key[:, :r], start, config.rope_theta), key[:, r:]), -1)


def mtp_projection(config, weights: dict, embed: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
    return fused_mtp_reference(
        embed, hidden, weights["enorm"], weights["hnorm"], weights["eh_proj"], config.rms_norm_eps
    )


def mtp_cache(
    config, weights: dict, layer: dict, embed: torch.Tensor, hidden: torch.Tensor, start: int
) -> tuple[torch.Tensor, torch.Tensor]:
    x = mtp_projection(config, weights, embed, hidden)
    x = rms_norm(x, layer["attn_norm_weight"], config.rms_norm_eps)
    return cache_rows(config, layer["mla_weights"], x, start, index=True)


def feed_forward(config, layer: dict, x: torch.Tensor) -> torch.Tensor:
    """Ungrouped noaux_tc. Correction bias affects selection only."""
    if "ffn_weights" in layer:
        return dense_ffn(x, **layer["ffn_weights"])
    gate = layer["gate_weights"]
    scores = F.linear(x, gate["weight"]).sigmoid()
    ranked = scores + gate["e_score_correction_bias"]
    ids = ranked.argsort(dim=-1, descending=True, stable=True)[:, : config.num_experts_per_tok]
    weights = scores.gather(1, ids)
    weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * config.routed_scaling_factor
    out = dense_ffn(x, **layer["shared_expert_weights"])
    for expert in ids.unique(sorted=True).tolist():
        rows, slots = (ids == expert).nonzero(as_tuple=True)
        params = layer["load_expert"](expert) if "load_expert" in layer else layer["routed_expert_weights"][expert]
        out[rows] += weights[rows, slots, None] * dense_ffn(x[rows], **params)
    return out


def decoder(
    config,
    layer: dict,
    hidden: torch.Tensor,
    *,
    shared: torch.Tensor | None = None,
    first_bank: torch.Tensor | None = None,
    block: int = 128,
    prefix_kv: torch.Tensor | None = None,
    prefix_keys: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """One complete visit. Pass 2 receives both the original selection and its layer's first bank."""
    if hidden.dtype != torch.float64 or block <= 0 or (first_bank is not None and shared is None):
        raise ValueError("expected FP64, a positive block size and pass-1 selections for pass 2")
    n = len(hidden)
    w = layer["mla_weights"]
    h, c, r = config.num_attention_heads, config.kv_lora_rank, config.qk_rope_head_dim
    nope = config.qk_nope_head_dim
    wb = w["kv_b_proj.weight"].view(h, nope + config.v_head_dim, c)
    offset = len(prefix_kv) if prefix_kv is not None else 0
    total = n + offset
    kv = hidden.new_empty((total, c + r))
    keys = hidden.new_empty((total, config.index_head_dim)) if shared is None else None
    if offset:
        kv[:offset] = prefix_kv
        if keys is not None:
            if prefix_keys is None or len(prefix_keys) != offset:
                raise ValueError("missing prefix index rows")
            keys[:offset] = prefix_keys
    selected = (
        shared if shared is not None else torch.full((n, min(total, config.index_topk)), MASKED_INDEX, dtype=torch.long)
    )
    output = torch.empty_like(hidden)
    for start in range(0, n, block):
        end = min(start + block, n)
        part = slice(start, end)
        start, end = start + offset, end + offset
        x = rms_norm(hidden[part], layer["attn_norm_weight"], config.rms_norm_eps)
        kv[start:end], key = cache_rows(config, w, x, start, index=keys is not None)
        qr = rms_norm(F.linear(x, w["q_a_proj.weight"]), w["q_a_layernorm.weight"], config.rms_norm_eps)
        if keys is not None:
            keys[start:end] = key
            iq = F.linear(qr, w["indexer.wq_b.weight"]).view(len(x), config.index_n_heads, -1)
            iq = torch.cat((rotate(iq[..., :r], start, config.rope_theta), iq[..., r:]), -1)
            weight = (
                F.linear(x, w["indexer.weights_proj.weight"]) * (config.index_n_heads * config.index_head_dim) ** -0.5
            )
            ids = index_topk(iq, keys, weight, start, config.index_topk)
            selected[part, : ids.shape[1]] = ids
        q = F.linear(qr, w["q_b_proj.weight"]).view(len(x), h, nope + r)
        latent = torch.einsum("shd,hdc->shc", q[..., :nope], wb[:, :nope])
        q = torch.cat((latent, rotate(q[..., nope:], start, config.rope_theta)), -1).transpose(0, 1)[None]
        if first_bank is None:
            bank_a, bank_b = kv[:end], kv[:0]
            window = selected[None, None, part, :0]
        else:
            lo = max(0, start - config.loop_window_size + 1)
            bank_a, bank_b = first_bank, kv[lo:end]
            window = window_indices(start, len(x), config.loop_window_size, kv_start=lo)
        attended = two_bank_sparse_mla(
            q, bank_a, selected[None, None, part], bank_b, window, (nope + r) ** -0.5, latent_dim=c
        )
        values = torch.einsum("hsc,hvc->shv", attended[0], wb[:, nope:])
        output[part] = hidden[part] + F.linear(values.flatten(1), w["o_proj.weight"])
    # Larger FFN blocks amortize the routed expert weight reads.
    for start in range(0, n, 5120):
        y = output[start : start + 5120]
        y += feed_forward(config, layer, rms_norm(y, layer["ffn_norm_weight"], config.rms_norm_eps))
    return output, kv, keys, selected
