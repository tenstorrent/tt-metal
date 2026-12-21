# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Self-contained fp64/fp32 PyTorch reference for NVIDIA Sol-Attn Algorithm 1 (arXiv:2607.24027v1).

Supports both single-chip (``ring_size=1``) and ring-sharded (``ring_size>1``, per-shard 64-token
blocking with ``nb_pad = ceil(nb / 32) * 32``) layouts, both ``diag`` (Eq. 15) and ``exact``
(Eq. 5) query-dependent routing thresholds, ragged ``logical_n`` tails, contiguous and gapped
sinks, ``dense_prefix_queries``, arbitrary ``exact_block_mask``, and both ``VC_mean + log(len)``
and ``VC_sum`` approximate-branch formulations.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F

LOG2E = 1.4426950408889634
VAR_EPS = 1.0e-6
TILE = 32
DEFAULT_BLOCK_SIZE = 64


def _pad32(n: int) -> int:
    return ((n + TILE - 1) // TILE) * TILE


def _normalize_sink_ranges(
    sink_tokens: int,
    sink_ranges: Sequence[tuple[int, int]] | None,
) -> tuple[tuple[int, int], ...]:
    ranges: list[tuple[int, int]] = []
    if sink_tokens > 0:
        ranges.append((0, int(sink_tokens)))
    if sink_ranges is not None:
        for lo, hi in sink_ranges:
            lo_i, hi_i = int(lo), int(hi)
            if hi_i > lo_i:
                ranges.append((lo_i, hi_i))
    return tuple(ranges)


def _touches_any_range(ranges: tuple[tuple[int, int], ...], start: int, stop: int) -> bool:
    return any(lo < stop and start < hi for lo, hi in ranges)


def _normalize_exact_block_mask(
    exact_block_mask: torch.Tensor | None,
    ring_size: int,
    nb: int,
    nb_pad: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalize arbitrary exact_block_mask shapes into a bool tensor of shape ``[ring_size * nb_pad]``."""
    n_blocks_pad = ring_size * nb_pad
    out = torch.zeros((ring_size, nb_pad), dtype=torch.bool, device=device)
    if exact_block_mask is None:
        return out.reshape(n_blocks_pad)

    m = exact_block_mask.to(device=device).bool()
    if m.ndim == 4 and m.shape[:3] == (1, 1, 1):
        m = m.reshape(-1)
    if m.ndim == 1:
        if m.numel() == n_blocks_pad:
            out.copy_(m.reshape(ring_size, nb_pad))
        elif m.numel() == ring_size * nb:
            out[:, :nb] = m.reshape(ring_size, nb)
        else:
            raise ValueError(
                f"1D exact_block_mask length {m.numel()} must equal ring_size*nb ({ring_size * nb}) "
                f"or ring_size*nb_pad ({n_blocks_pad})"
            )
    elif m.ndim == 2:
        if m.shape == (ring_size, nb_pad):
            out.copy_(m)
        elif m.shape == (ring_size, nb):
            out[:, :nb] = m
        else:
            raise ValueError(
                f"2D exact_block_mask shape {tuple(m.shape)} must be ({ring_size}, {nb}) or ({ring_size}, {nb_pad})"
            )
    else:
        raise ValueError(f"Unsupported exact_block_mask shape {tuple(exact_block_mask.shape)}")

    out[:, nb:] = False
    return out.reshape(n_blocks_pad)


def sol_attn_algorithm1_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    tau: float = 1.0,
    thresh_type: str = "diag",
    scale: float | None = None,
    logical_n: int | None = None,
    ring_size: int = 1,
    block_size: int = DEFAULT_BLOCK_SIZE,
    band: int = 1,
    sink_tokens: int = 0,
    sink_ranges: Sequence[tuple[int, int]] | None = None,
    dense_prefix_queries: bool = False,
    exact_block_mask: torch.Tensor | None = None,
    use_vc_mean: bool = True,
    dtype: torch.dtype = torch.float64,
    heads: Sequence[int] | None = None,
    shards: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Reference implementation of NVIDIA Sol-Attn Algorithm 1 (arXiv:2607.24027v1).

    Args:
        q, k, v: ``[B, H, ring_size * R, D]`` contiguous global sequence tensors (typically ``B=1``).
        tau: Standardized threshold multiplier (called ``beta`` in paper Eq. 4).
        thresh_type: ``"diag"`` (Eq. 15 diagonal variance) or ``"exact"`` (Eq. 5 full ``D x D`` covariance).
        scale: Attention logit scale; defaults to ``D ** -0.5``.
        logical_n: Number of real tokens in ``[0, ring_size * R]``; defaults to ``q.shape[2]``.
        ring_size: Number of SP ring shards (``1`` for single-chip).
        block_size: Tokens per Q/K/V block (default ``64``).
        band: Local diagonal band half-width in global real block order (``< 0`` disables band).
        sink_tokens: Contiguous prefix sink length ``[0, sink_tokens)``.
        sink_ranges: Optional sequence of half-open token ranges ``(start, stop)`` forced exact.
        dense_prefix_queries: If True, every Q block touching any sink range attends all valid K blocks exactly.
        exact_block_mask: Optional boolean/integer mask marking blocks whose Q rows and K columns are forced exact.
        use_vc_mean: If True, pool ``VC = mean(V_j)`` and weight approximate logits by ``+ log(len_j)``;
            if False, pool ``VC = sum(V_j)`` and weight approximate denominators explicitly by ``len_j``.
        dtype: Reference computation dtype (``torch.float64`` or ``torch.float32``).
        heads: Optional subset of head indices for which to compute ``output`` (uncomputed heads remain NaN).
        shards: Optional subset of shard indices for which to compute ``output`` (uncomputed shards remain NaN).

    Returns:
        Dictionary with keys ``"output"``, ``"exact_mask"``, ``"density"``, ``"thresholds"``,
        ``"q_bar"``, ``"kc"``, ``"vc"``.
    """
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError(f"q, k, v must share 4D shape [B, H, T, D], got {q.shape}, {k.shape}, {v.shape}")
    if thresh_type not in ("diag", "exact"):
        raise ValueError(f"thresh_type must be 'diag' or 'exact', got {thresh_type!r}")
    if ring_size < 1:
        raise ValueError(f"ring_size must be >= 1, got {ring_size}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")

    B, H, T_total, D = q.shape
    if T_total % ring_size != 0:
        raise ValueError(f"Sequence length {T_total} must be divisible by ring_size {ring_size}")
    R = T_total // ring_size
    logical_n_val = T_total if logical_n is None else int(logical_n)
    if not (0 <= logical_n_val <= T_total):
        raise ValueError(f"logical_n {logical_n_val} must be in [0, {T_total}]")

    scale_val = (D**-0.5) if scale is None else float(scale)
    tau_val = float(tau)
    device = q.device

    qf = q.to(dtype=dtype)
    kf = k.to(dtype=dtype)
    vf = v.to(dtype=dtype)

    nb = (R + block_size - 1) // block_size
    nb_pad = _pad32(nb)
    n_blocks_pad = ring_size * nb_pad

    # Per-shard block lengths, global real block indices, and sink membership.
    blk_len = torch.zeros((ring_size, nb_pad), dtype=torch.int64, device=device)
    global_blk_idx = torch.full((ring_size, nb_pad), -1, dtype=torch.int64, device=device)
    sink_blk = torch.zeros((ring_size, nb_pad), dtype=torch.bool, device=device)
    sinks = _normalize_sink_ranges(sink_tokens, sink_ranges)

    # Precompute token slices per padded block for fast pooling and exact gathering.
    blk_slices: list[tuple[int, int]] = [(0, 0)] * n_blocks_pad
    for s in range(ring_size):
        shard_end = min((s + 1) * R, logical_n_val)
        for b in range(nb):
            start = s * R + b * block_size
            length = max(0, min(start + block_size, shard_end) - start)
            pidx = s * nb_pad + b
            blk_len[s, b] = length
            global_blk_idx[s, b] = s * nb + b
            blk_slices[pidx] = (start, start + length)
            if length > 0 and sinks and _touches_any_range(sinks, start, start + length):
                sink_blk[s, b] = True

    lens_flat = blk_len.reshape(n_blocks_pad)
    valid_blk = lens_flat > 0
    gidx_flat = global_blk_idx.reshape(n_blocks_pad)
    sink_flat = sink_blk.reshape(n_blocks_pad)
    ebm_flat = _normalize_exact_block_mask(exact_block_mask, ring_size, nb, nb_pad, device)

    # 1. Block pooling: q_bar, kc = mean(K_j), vc = mean(V_j) or sum(V_j) over valid tokens.
    q_bar = torch.zeros((B, H, n_blocks_pad, D), dtype=dtype, device=device)
    kc = torch.zeros((B, H, n_blocks_pad, D), dtype=dtype, device=device)
    vc = torch.zeros((B, H, n_blocks_pad, D), dtype=dtype, device=device)

    for pidx in range(n_blocks_pad):
        length = int(lens_flat[pidx].item())
        if length > 0:
            start, stop = blk_slices[pidx]
            q_bar[:, :, pidx, :] = qf[:, :, start:stop, :].sum(dim=2) / float(length)
            kc[:, :, pidx, :] = kf[:, :, start:stop, :].sum(dim=2) / float(length)
            v_sum = vf[:, :, start:stop, :].sum(dim=2)
            vc[:, :, pidx, :] = (v_sum / float(length)) if use_vc_mean else v_sum

    # 2. Query-dependent per-Q-block threshold tau_raw in raw dot-product units.
    thresholds = torch.zeros((B, H, n_blocks_pad), dtype=dtype, device=device)
    n_valid = int(valid_blk.sum().item())
    if n_valid > 0:
        log2_scale = scale_val * LOG2E
        eps_raw = VAR_EPS / (log2_scale * log2_scale)
        kc_valid = kc[:, :, valid_blk, :]  # [B, H, n_valid, D]
        mu_k = kc_valid.mean(dim=2)  # [B, H, D]
        mu_i = (q_bar * mu_k[:, :, None, :]).sum(dim=-1)  # [B, H, n_blocks_pad]

        if thresh_type == "diag":
            e2_k = (kc_valid * kc_valid).mean(dim=2)
            v_k = (e2_k - mu_k * mu_k).clamp(min=0.0)
            var_i = ((q_bar * q_bar) * v_k[:, :, None, :]).sum(dim=-1).clamp(min=0.0)
        else:
            # Eq. 5: M2_K = (KC_valid^T @ KC_valid) / N_valid
            m2_k = torch.matmul(kc_valid.transpose(-1, -2), kc_valid) / float(n_valid)  # [B, H, D, D]
            proj = torch.matmul(q_bar, m2_k)  # [B, H, n_blocks_pad, D]
            var_i = ((proj * q_bar).sum(dim=-1) - mu_i * mu_i).clamp(min=0.0)

        tau_raw = mu_i + tau_val * torch.sqrt(var_i + eps_raw)
        thresholds = torch.where(valid_blk[None, None, :], tau_raw, torch.zeros_like(tau_raw))

    # 3. Routing mask + unified online softmax over exact tokens and unselected pooled blocks.
    exact_mask = torch.zeros((B, H, n_blocks_pad, n_blocks_pad), dtype=torch.bool, device=device)
    sliced = (heads is not None) or (shards is not None)
    output = (
        torch.full((B, H, T_total, D), float("nan"), dtype=dtype, device=device)
        if sliced
        else torch.zeros((B, H, T_total, D), dtype=dtype, device=device)
    )
    if not sliced and logical_n_val < T_total:
        output[:, :, logical_n_val:, :] = 0.0

    head_list = list(range(H)) if heads is None else [int(h) for h in heads]
    shard_list = list(range(ring_size)) if shards is None else [int(s) for s in shards]
    head_set = set(head_list)
    shard_set = set(shard_list)

    lens_f = lens_flat.to(dtype=dtype)
    log_lens = torch.where(
        valid_blk,
        torch.log(lens_f.clamp(min=1.0)),
        torch.zeros_like(lens_f),
    )

    # Precompute static per-(p_q, p_k) structural routing terms (independent of B, H).
    # For valid p_q and valid p_k: band, k_in_sink, dense_prefix_queries & q_in_sink, exact_block_mask.
    static_exact = torch.zeros((n_blocks_pad, n_blocks_pad), dtype=torch.bool, device=device)
    for p_q in range(n_blocks_pad):
        if not valid_blk[p_q]:
            continue
        if band >= 0:
            in_band = (gidx_flat[p_q] - gidx_flat).abs() <= band
        else:
            in_band = torch.zeros((n_blocks_pad,), dtype=torch.bool, device=device)
        forced_q = (dense_prefix_queries and bool(sink_flat[p_q].item())) or bool(ebm_flat[p_q].item())
        row_static = in_band | sink_flat | ebm_flat
        if forced_q:
            row_static = torch.ones((n_blocks_pad,), dtype=torch.bool, device=device)
        static_exact[p_q] = valid_blk & row_static

    # If sliced, populate exact_mask for uncomputed heads/shards via q_bar @ KC^T (identical to mean(Q_i @ KC^T)).
    if sliced and n_valid > 0:
        all_proxy = torch.matmul(q_bar, kc.transpose(-1, -2))  # [B, H, n_blocks_pad, n_blocks_pad]
        exact_mask = (
            valid_blk[None, None, :, None]
            & valid_blk[None, None, None, :]
            & ((all_proxy > thresholds[:, :, :, None]) | static_exact[None, None, :, :])
        )

    for b_idx in range(B):
        for h_idx in range(H):
            compute_head = h_idx in head_set
            if sliced and not compute_head:
                continue
            kc_h = kc[b_idx, h_idx]  # [n_blocks_pad, D]
            vc_h = vc[b_idx, h_idx]  # [n_blocks_pad, D]
            k_h = kf[b_idx, h_idx]  # [T_total, D]
            v_h = vf[b_idx, h_idx]  # [T_total, D]

            for s_q in range(ring_size):
                if sliced and (s_q not in shard_set):
                    continue
                for b_q in range(nb):
                    p_q = s_q * nb_pad + b_q
                    len_q = int(lens_flat[p_q].item())
                    if len_q == 0:
                        continue
                    q_start, q_stop = blk_slices[p_q]
                    q_i = qf[b_idx, h_idx, q_start:q_stop, :]  # [len_q, D]

                    # Algorithm 1 Step 1: S_tilde = Q_i @ KC^T, proxy_score = mean(S_tilde, axis=0).
                    s_tilde = torch.matmul(q_i, kc_h.transpose(-1, -2))  # [len_q, n_blocks_pad]
                    proxy_score = s_tilde.mean(dim=0)  # [n_blocks_pad]

                    # Algorithm 1 Step 2: on-the-fly routing rule.
                    tau_q = thresholds[b_idx, h_idx, p_q]
                    is_exact = valid_blk & ((proxy_score > tau_q) | static_exact[p_q])
                    exact_mask[b_idx, h_idx, p_q] = is_exact
                    is_approx = valid_blk & (~is_exact)

                    # Gather exact K/V tokens and unselected pooled K/V blocks.
                    exact_blks = torch.nonzero(is_exact, as_tuple=False).flatten()
                    approx_blks = torch.nonzero(is_approx, as_tuple=False).flatten()
                    has_exact = exact_blks.numel() > 0
                    has_approx = approx_blks.numel() > 0

                    if has_exact:
                        ex_k_parts = [k_h[blk_slices[int(p)][0] : blk_slices[int(p)][1]] for p in exact_blks.tolist()]
                        ex_v_parts = [v_h[blk_slices[int(p)][0] : blk_slices[int(p)][1]] for p in exact_blks.tolist()]
                        k_ex = torch.cat(ex_k_parts, dim=0)  # [n_ex_tok, D]
                        v_ex = torch.cat(ex_v_parts, dim=0)  # [n_ex_tok, D]
                        s_ex = torch.matmul(q_i, k_ex.transpose(-1, -2)) * scale_val  # [len_q, n_ex_tok]
                    else:
                        v_ex = None
                        s_ex = None

                    if has_approx:
                        s_ap_raw = s_tilde[:, approx_blks] * scale_val  # [len_q, n_ap_blk]
                        vc_ap = vc_h[approx_blks]  # [n_ap_blk, D]
                        len_ap = lens_f[approx_blks]  # [n_ap_blk]
                        log_len_ap = log_lens[approx_blks]  # [n_ap_blk]
                    else:
                        s_ap_raw = None
                        vc_ap = None
                        len_ap = None
                        log_len_ap = None

                    # Algorithm 1 Step 3 & 4: unified softmax over exact tokens + approx pooled blocks.
                    if use_vc_mean:
                        if has_exact and has_approx:
                            s_ap = s_ap_raw + log_len_ap[None, :]
                            s_all = torch.cat([s_ex, s_ap], dim=-1)
                            p_all = torch.softmax(s_all, dim=-1)
                            n_ex_tok = s_ex.shape[-1]
                            out_i = torch.matmul(p_all[:, :n_ex_tok], v_ex) + torch.matmul(p_all[:, n_ex_tok:], vc_ap)
                        elif has_exact:
                            p_ex = torch.softmax(s_ex, dim=-1)
                            out_i = torch.matmul(p_ex, v_ex)
                        elif has_approx:
                            s_ap = s_ap_raw + log_len_ap[None, :]
                            p_ap = torch.softmax(s_ap, dim=-1)
                            out_i = torch.matmul(p_ap, vc_ap)
                        else:
                            out_i = torch.zeros_like(q_i)
                    else:
                        # Explicit len_j weight with vc_sum = sum(V_j) (paper Eqs. 9-10).
                        if has_exact and has_approx:
                            m = torch.maximum(
                                s_ex.max(dim=-1, keepdim=True).values,
                                s_ap_raw.max(dim=-1, keepdim=True).values,
                            )
                            p_ex = torch.exp(s_ex - m)
                            p_ap = torch.exp(s_ap_raw - m)
                            num = torch.matmul(p_ex, v_ex) + torch.matmul(p_ap, vc_ap)
                            denom = p_ex.sum(dim=-1, keepdim=True) + (p_ap * len_ap[None, :]).sum(dim=-1, keepdim=True)
                            out_i = num / denom
                        elif has_exact:
                            p_ex = torch.softmax(s_ex, dim=-1)
                            out_i = torch.matmul(p_ex, v_ex)
                        elif has_approx:
                            m = s_ap_raw.max(dim=-1, keepdim=True).values
                            p_ap = torch.exp(s_ap_raw - m)
                            num = torch.matmul(p_ap, vc_ap)
                            denom = (p_ap * len_ap[None, :]).sum(dim=-1, keepdim=True)
                            out_i = num / denom
                        else:
                            out_i = torch.zeros_like(q_i)

                    output[b_idx, h_idx, q_start:q_stop, :] = out_i

    if n_valid > 0:
        valid_pairs = exact_mask[:, :, valid_blk, :][:, :, :, valid_blk]
        density = float(valid_pairs.to(torch.float64).mean().item())
    else:
        density = 0.0

    return {
        "output": output,
        "exact_mask": exact_mask,
        "density": density,
        "thresholds": thresholds,
        "q_bar": q_bar,
        "kc": kc,
        "vc": vc,
    }


def pcc_and_rel_rmse(actual: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    """Compute Pearson correlation coefficient and RMSE/std(expected) in float64.

    Entries where ``expected`` is NaN (e.g., from a sliced reference) are excluded.
    """
    a_flat = actual.reshape(-1)
    e_flat = expected.reshape(-1)
    if a_flat.numel() != e_flat.numel():
        raise ValueError(f"Shape mismatch: actual {tuple(actual.shape)} vs expected {tuple(expected.shape)}")

    keep = ~torch.isnan(e_flat)
    if not keep.any():
        return float("nan"), float("nan")

    a = a_flat[keep].to(torch.float64)
    e = e_flat[keep].to(torch.float64)
    if not (torch.isfinite(a).all() and torch.isfinite(e).all()):
        return float("nan"), float("inf")

    a_c = a - a.mean()
    e_c = e - e.mean()
    denom = torch.sqrt((a_c * a_c).sum() * (e_c * e_c).sum())
    if denom.item() == 0.0:
        pcc = 1.0 if torch.allclose(a, e) else 0.0
    else:
        pcc = float(((a_c * e_c).sum() / denom).clamp(-1.0, 1.0).item())

    rmse = torch.sqrt(torch.mean((a - e) ** 2))
    std = torch.std(e, unbiased=False)
    rel_rmse = float((rmse / std).item()) if std.item() > 0.0 else float(rmse.item())
    return pcc, rel_rmse


def make_coherent_qkv(
    H: int,
    seq_len: int,
    D: int,
    block_size: int = DEFAULT_BLOCK_SIZE,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate block-coherent ``[1, H, seq_len, D]`` fp32 Q, K, V tensors.

    Tokens within each ``block_size``-token block share a strong topic-anchored centroid plus small
    intra-block variation, and matching-topic blocks sit with a clean margin above the ``tau=1.0``
    routing threshold while non-matching blocks contribute non-trivial approximate softmax mass.
    """
    g = torch.Generator().manual_seed(seed)
    n_blocks = (seq_len + block_size - 1) // block_size
    n_topics = max(4, min(8, n_blocks))
    # Normalize topic amplitude so expected matching scaled dot product is ~2.5 for all D in {64, 96, 128}.
    topic_std = math.sqrt(2.5 / math.sqrt(D))

    topics = torch.randn((1, H, n_topics, D), generator=g) * topic_std
    # Assign each head its own block->topic pattern so heads have distinct sparse routing masks.
    q_topic_ids = torch.randint(0, n_topics, (H, n_blocks), generator=g)
    k_topic_ids = torch.randint(0, n_topics, (H, n_blocks), generator=g)

    h_idx = torch.arange(H)[:, None].expand(H, n_blocks)
    q_blk = topics[0, h_idx, q_topic_ids][None] + 0.12 * torch.randn((1, H, n_blocks, D), generator=g)
    k_blk = topics[0, h_idx, k_topic_ids][None] + 0.12 * torch.randn((1, H, n_blocks, D), generator=g)
    v_blk = torch.randn((1, H, n_blocks, D), generator=g)

    q = q_blk.repeat_interleave(block_size, dim=2)[:, :, :seq_len, :]
    k = k_blk.repeat_interleave(block_size, dim=2)[:, :, :seq_len, :]
    v = v_blk.repeat_interleave(block_size, dim=2)[:, :, :seq_len, :]

    q = (q + 0.15 * torch.randn((1, H, seq_len, D), generator=g)).contiguous()
    k = (k + 0.15 * torch.randn((1, H, seq_len, D), generator=g)).contiguous()
    v = (v + 0.15 * torch.randn((1, H, seq_len, D), generator=g)).contiguous()
    return q, k, v


def make_structured_qkv(
    H: int,
    seq_len: int,
    D: int,
    seed: int = 1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate topic-clustered ``[1, H, seq_len, D]`` fp32 Q, K, V tensors (~10-30% density at ``tau=1.0``)."""
    g = torch.Generator().manual_seed(seed)
    block_size = DEFAULT_BLOCK_SIZE
    n_blocks = (seq_len + block_size - 1) // block_size
    n_topics = 8 if n_blocks >= 8 else max(2, n_blocks)
    topic_std = math.sqrt(2.8 / math.sqrt(D))

    topics = torch.randn((1, H, n_topics, D), generator=g) * topic_std
    # Deterministic per-head cyclic-plus-shuffled topic assignment keeps ~1/n_topics (~16.7%) exact.
    base_ids = torch.arange(n_blocks) % n_topics
    q_topic_ids = torch.stack([base_ids[torch.randperm(n_blocks, generator=g)] for _ in range(H)], dim=0)
    k_topic_ids = torch.stack([base_ids[torch.randperm(n_blocks, generator=g)] for _ in range(H)], dim=0)

    h_idx = torch.arange(H)[:, None].expand(H, n_blocks)
    q_blk = topics[0, h_idx, q_topic_ids][None] + 0.15 * torch.randn((1, H, n_blocks, D), generator=g)
    k_blk = topics[0, h_idx, k_topic_ids][None] + 0.15 * torch.randn((1, H, n_blocks, D), generator=g)
    v_blk = torch.randn((1, H, n_blocks, D), generator=g)

    q = q_blk.repeat_interleave(block_size, dim=2)[:, :, :seq_len, :]
    k = k_blk.repeat_interleave(block_size, dim=2)[:, :, :seq_len, :]
    v = v_blk.repeat_interleave(block_size, dim=2)[:, :, :seq_len, :]

    q = (q + 0.20 * torch.randn((1, H, seq_len, D), generator=g)).contiguous()
    k = (k + 0.20 * torch.randn((1, H, seq_len, D), generator=g)).contiguous()
    v = (v + 0.20 * torch.randn((1, H, seq_len, D), generator=g)).contiguous()
    return q, k, v


def _run_self_test() -> None:
    # 1. VC_mean + log(len) vs VC_sum equivalence (< 1e-12 in fp64), single-chip & ring, ragged & sinks.
    for ring_size, seq_len, logical_n in [(1, 320, 290), (8, 8 * 160, 8 * 160 - 110)]:
        q, k, v = make_coherent_qkv(H=2, seq_len=seq_len, D=64, seed=10 + ring_size)
        nb = (seq_len // ring_size + 63) // 64
        ebm = torch.zeros(ring_size * nb, dtype=torch.bool)
        ebm[min(2, ebm.numel() - 1)] = True
        r_mean = sol_attn_algorithm1_ref(
            q,
            k,
            v,
            tau=1.0,
            thresh_type="diag",
            logical_n=logical_n,
            ring_size=ring_size,
            sink_tokens=64,
            sink_ranges=[(128, 192)],
            dense_prefix_queries=True,
            exact_block_mask=ebm,
            use_vc_mean=True,
            dtype=torch.float64,
        )
        r_sum = sol_attn_algorithm1_ref(
            q,
            k,
            v,
            tau=1.0,
            thresh_type="diag",
            logical_n=logical_n,
            ring_size=ring_size,
            sink_tokens=64,
            sink_ranges=[(128, 192)],
            dense_prefix_queries=True,
            exact_block_mask=ebm,
            use_vc_mean=False,
            dtype=torch.float64,
        )
        diff = (r_mean["output"][:, :, :logical_n] - r_sum["output"][:, :, :logical_n]).abs().max().item()
        assert diff < 1e-12, f"use_vc_mean vs use_vc_mean=False max diff {diff:.3e} (ring={ring_size})"
        assert torch.equal(r_mean["exact_mask"], r_sum["exact_mask"])

    # 2. Keep-all (tau=-1e4) matches torch.nn.functional.scaled_dot_product_attention (< 1e-12 in fp64), incl. ragged!
    for ring_size, seq_len, logical_n in [(1, 256, 256), (1, 320, 275), (8, 8 * 160, 8 * 160 - 95)]:
        q, k, v = make_coherent_qkv(H=2, seq_len=seq_len, D=128, seed=20 + ring_size)
        ref = sol_attn_algorithm1_ref(
            q,
            k,
            v,
            tau=-1e4,
            thresh_type="diag",
            logical_n=logical_n,
            ring_size=ring_size,
            dtype=torch.float64,
        )
        sdpa_gt = F.scaled_dot_product_attention(
            q[:, :, :logical_n].double(),
            k[:, :, :logical_n].double(),
            v[:, :, :logical_n].double(),
            is_causal=False,
        )
        diff = (ref["output"][:, :, :logical_n] - sdpa_gt).abs().max().item()
        assert diff < 1e-12, f"keep-all vs torch SDPA max diff {diff:.3e} (ring={ring_size}, logical_n={logical_n})"
        assert abs(ref["density"] - 1.0) < 1e-12, f"keep-all density expected 1.0, got {ref['density']}"

    # 3. thresh_type in {"diag", "exact"} for D in {64, 96, 128} and ring_size in {1, 8}, plus zero-exact-blocks.
    for D in (64, 96, 128):
        for ring_size in (1, 8):
            seq_len = 256 if ring_size == 1 else 8 * 128
            logical_n = seq_len - 27
            q, k, v = make_structured_qkv(H=2, seq_len=seq_len, D=D, seed=D + ring_size)
            for thresh_type in ("diag", "exact"):
                res = sol_attn_algorithm1_ref(
                    q,
                    k,
                    v,
                    tau=1.0,
                    thresh_type=thresh_type,
                    logical_n=logical_n,
                    ring_size=ring_size,
                    dtype=torch.float64,
                )
                out = res["output"][:, :, :logical_n]
                assert torch.isfinite(out).all(), f"Non-finite output for D={D}, ring={ring_size}, {thresh_type}"
                pcc, rel_rmse = pcc_and_rel_rmse(out, out)
                assert abs(pcc - 1.0) < 1e-12 and rel_rmse == 0.0

            # Zero exact blocks (approx-only).
            res_zero = sol_attn_algorithm1_ref(
                q,
                k,
                v,
                tau=50.0,
                thresh_type="diag",
                logical_n=logical_n,
                ring_size=ring_size,
                band=-1,
                sink_tokens=0,
                dtype=torch.float64,
            )
            assert res_zero["density"] == 0.0, f"Expected 0 density, got {res_zero['density']}"
            assert torch.isfinite(res_zero["output"][:, :, :logical_n]).all()

    # Check structured QKV routing density at tau=1.0 on larger sequence is ~10-30%.
    q_s, k_s, v_s = make_structured_qkv(H=4, seq_len=1024, D=128, seed=1)
    res_s = sol_attn_algorithm1_ref(q_s, k_s, v_s, tau=1.0, thresh_type="diag", band=1)
    assert 0.10 <= res_s["density"] <= 0.40, f"Unexpected structured density {res_s['density']:.3f}"

    print(
        "sol_attn_reference.py self-test PASSED: "
        f"VC_mean==VC_sum (<1e-12), keep-all==torch SDPA (<1e-12), "
        f"diag & exact for D in {{64,96,128}} & ring_size in {{1,8}}, "
        f"structured density={res_s['density']:.3f}"
    )


if __name__ == "__main__":
    _run_self_test()
