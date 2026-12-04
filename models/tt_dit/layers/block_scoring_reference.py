# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""CPU reference of the block-selection pre-pass of block-sparse attention, and of the attention it feeds.

Two scoring modes on ``q``, ``k`` of shape ``[H, N, d]`` (non-causal, one row per head) share one pre-pass:

1. reduce Q and K per cell of ``cell_size`` tokens,
2. score the cells: one matrix product of the reduced tensors, scaled,
3. combine the cells of every block pair into one block score,
4. select key blocks per query block.

``dba`` is Dual-Band Attention (arXiv 2612.01823v1, sections II-C and III-A, Algorithms 1 and 2): dual-band folding,
softmax over the key cells and block sums, then top-p. ``subblock`` is the SubBlock router of SGLang
(sgl-project/sglang at a054153, ``subblock_sparse/router.py`` and ``kernels.py``): cell means, log-sum-exp, then
top-k. All math runs in ``dtype`` (float64 by default); no bf16 or fp32 rounding of intermediates is modelled.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch

DBA = "dba"
SUBBLOCK = "subblock"


def _check_multiple(length: int, size: int, what: str) -> None:
    if size <= 0 or length <= 0 or length % size:
        raise ValueError(f"{what} {length} is not a positive multiple of {size}")


def _check_patch_size(patch_size: int) -> None:
    if patch_size < 2 or patch_size % 2:
        raise ValueError(f"patch size must be even and at least 2, got {patch_size}")


def _cells(x: torch.Tensor, cell_size: int, dtype: torch.dtype) -> torch.Tensor:
    """``[H, N, d]`` as ``[H, N / cell_size, cell_size, d]`` in ``dtype``."""
    if x.dim() != 3:
        raise ValueError(f"expected [H, N, d], got {tuple(x.shape)}")
    heads, length, dim = x.shape
    _check_multiple(length, cell_size, "sequence length")
    return x.to(dtype).reshape(heads, length // cell_size, cell_size, dim)


def _block_view(cells: torch.Tensor, factor: int) -> torch.Tensor:
    """``[H, cells_q, cells_k]`` as ``[H, blocks_q, factor, blocks_k, factor]``."""
    heads, rows, cols = cells.shape
    _check_multiple(rows, factor, "query cell count")
    _check_multiple(cols, factor, "key cell count")
    return cells.reshape(heads, rows // factor, factor, cols // factor, factor)


def dual_band_layout(patch_size: int) -> torch.Tensor:
    """Sampled key columns per query row of a patch, int64 ``[B_p, 2]``: the paper's closed form ``C_i``.

    The paper states it for ``B_p`` in 8, 16, 32; any even ``B_p`` is accepted.
    """
    _check_patch_size(patch_size)
    first = patch_size - 2 - 2 * (torch.arange(patch_size) % (patch_size // 2))
    return torch.stack([first, first + 1], dim=-1)


def search_dual_band_layout(patch_size: int) -> torch.Tensor:
    """Algorithm 1: exhaustive search over the row shift ``S`` and the first start ``s_0``, int64 ``[B_p, 2]``.

    As written, the first feasible layout that reaches the maximum diagonal coverage wins (``D > D*``).
    """
    _check_patch_size(patch_size)
    best_coverage = -1
    best_starts: list[int] = []
    for shift in range(patch_size):
        for start in range(patch_size - 1):
            starts = [(start + row * shift) % patch_size for row in range(patch_size)]
            if all(s <= patch_size - 2 for s in starts):
                hits = [0] * patch_size
                for s in starts:
                    hits[s] += 1
                    hits[s + 1] += 1
                if all(h == 2 for h in hits):
                    coverage = len({row - col for row, s in enumerate(starts) for col in (s, s + 1)})
                    if coverage > best_coverage:
                        best_coverage, best_starts = coverage, starts
    first = torch.tensor(best_starts, dtype=torch.int64)
    return torch.stack([first, first + 1], dim=-1)


def dba_fold(
    q: torch.Tensor, k: torch.Tensor, patch_size: int = 16, dtype: torch.dtype = torch.float64
) -> tuple[torch.Tensor, torch.Tensor]:
    """Algorithm 2's folded tensors, each ``[H, N / B_p, (B_p / 2) * d]``.

    Slot ``i`` of a patch holds ``q_i + q_{i + B_p/2}`` and ``k_{B_p-2-2i} + k_{B_p-1-2i}``.
    """
    _check_patch_size(patch_size)
    half = patch_size // 2
    q_patches, k_patches = _cells(q, patch_size, dtype), _cells(k, patch_size, dtype)
    k_first = patch_size - 2 - 2 * torch.arange(half)
    q_folded = q_patches[:, :, :half] + q_patches[:, :, half:]
    k_folded = k_patches[:, :, k_first] + k_patches[:, :, k_first + 1]
    return q_folded.flatten(2), k_folded.flatten(2)


def subblock_pool(
    q: torch.Tensor, k: torch.Tensor, sub_size: int = 16, dtype: torch.dtype = torch.float64
) -> tuple[torch.Tensor, torch.Tensor]:
    """SubBlock's reduced tensors: the mean of every ``sub_size`` rows of Q and of K, each ``[H, N / sub_size, d]``."""
    return _cells(q, sub_size, dtype).mean(dim=2), _cells(k, sub_size, dtype).mean(dim=2)


def cell_scores(q_reduced: torch.Tensor, k_reduced: torch.Tensor) -> torch.Tensor:
    """Unscaled cell score matrix ``[H, cells_q, cells_k]``: one matrix product of the reduced tensors."""
    return q_reduced @ k_reduced.transpose(-1, -2)


def combine_softmax_sum(scores: torch.Tensor, factor: int) -> torch.Tensor:
    """DBA: softmax over the key cells, then the sum over the ``factor x factor`` cells of every block pair."""
    return _block_view(torch.softmax(scores, dim=-1), factor).sum(dim=(2, 4))


def combine_logsumexp(scores: torch.Tensor, factor: int) -> torch.Tensor:
    """SubBlock: log-sum-exp over the ``factor x factor`` cells of every block pair."""
    return torch.logsumexp(_block_view(scores, factor), dim=(2, 4))


def _dba_divisor(cell_size: int, dim: int) -> float:
    return 2 * cell_size * math.sqrt(dim)


def _subblock_divisor(cell_size: int, dim: int) -> float:
    return math.sqrt(dim)


@dataclass(frozen=True)
class ScoringMode:
    """One scoring mode: how Q and K are reduced per cell, what divides the cell scores, how cells combine."""

    reduce: Callable[[torch.Tensor, torch.Tensor, int, torch.dtype], tuple[torch.Tensor, torch.Tensor]]
    divisor: Callable[[int, int], float]
    combine: Callable[[torch.Tensor, int], torch.Tensor]


SCORING_MODES = {
    DBA: ScoringMode(dba_fold, _dba_divisor, combine_softmax_sum),
    SUBBLOCK: ScoringMode(subblock_pool, _subblock_divisor, combine_logsumexp),
}


def _scoring_mode(mode: str) -> ScoringMode:
    if mode not in SCORING_MODES:
        raise ValueError(f"unknown scoring mode {mode!r}, expected one of {sorted(SCORING_MODES)}")
    return SCORING_MODES[mode]


def scaled_cell_scores(
    q: torch.Tensor, k: torch.Tensor, mode: str, cell_size: int = 16, dtype: torch.dtype = torch.float64
) -> torch.Tensor:
    """Pre-pass steps 1 and 2, ``[H, N / cell_size, N / cell_size]``.

    ``dba``: ``I / (2 B_p sqrt(d))``. ``subblock``: ``mean(Q_a) . mean(K_b) / sqrt(d)``.
    """
    spec = _scoring_mode(mode)
    q_reduced, k_reduced = spec.reduce(q, k, cell_size, dtype)
    return cell_scores(q_reduced, k_reduced) / spec.divisor(cell_size, q.shape[-1])


def block_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    mode: str,
    block_size: int,
    cell_size: int = 16,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Pre-pass steps 1 to 3: the block scores of one mode, ``[H, N / block_size, N / block_size]``."""
    _check_multiple(block_size, cell_size, "block size")
    scaled = scaled_cell_scores(q, k, mode, cell_size, dtype)
    return _scoring_mode(mode).combine(scaled, block_size // cell_size)


def dba_patch_scores_direct(
    q: torch.Tensor, k: torch.Tensor, patch_size: int = 16, dtype: torch.dtype = torch.float64
) -> torch.Tensor:
    """Raw patch scores ``I[h, m, n] = sum_i sum_{j in C_i} q_i . k_j`` by explicit sampling, ``[H, N/B_p, N/B_p]``."""
    layout = dual_band_layout(patch_size).tolist()
    q_patches, k_patches = _cells(q, patch_size, dtype), _cells(k, patch_size, dtype)
    scores = q_patches.new_zeros(q_patches.shape[0], q_patches.shape[1], k_patches.shape[1])
    for row, cols in enumerate(layout):
        for col in cols:
            scores += q_patches[:, :, row] @ k_patches[:, :, col].transpose(-1, -2)
    return scores


def dba_patch_scores_folded(
    q: torch.Tensor, k: torch.Tensor, patch_size: int = 16, dtype: torch.dtype = torch.float64
) -> torch.Tensor:
    """Raw patch scores by tensor folding (Algorithm 2): one matrix product of the folded tensors."""
    return cell_scores(*dba_fold(q, k, patch_size, dtype))


def dba_block_weights(
    q: torch.Tensor,
    k: torch.Tensor,
    patch_size: int = 16,
    block_size: int = 128,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """DBA block importance ``W[h, u, v]``, ``[H, N / B, N / B]``.

    Folded patch scores over ``2 B_p sqrt(d)``, softmax over the key patches, sum over the patches of a block pair.
    """
    return block_scores(q, k, DBA, block_size, patch_size, dtype)


def subblock_block_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    sub_size: int = 16,
    block_size: int = 64,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """SubBlock block scores ``log sum_{a, b} exp(mean(Q_{u,a}) . mean(K_{v,b}) / sqrt(d))``, natural log.

    ``a``, ``b`` run over the sub-blocks of query block ``u`` and key block ``v``; ``[H, N / block, N / block]``.
    """
    return block_scores(q, k, SUBBLOCK, block_size, sub_size, dtype)


def select_top_p(weights: torch.Tensor, tau: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The paper's selection: per row, key blocks in descending weight until the running sum is >= tau * row total.

    Returns the bool mask ``[H, N_B, N_B]`` and the kept count per row ``[H, N_B]``: the shortest such prefix, never
    empty. The paper leaves ties open; our choice is the lower key-block index first. Sums are running sums in that
    order, in the dtype of ``weights``, and the row total is the last of them.
    """
    if not 0.0 < tau <= 1.0:
        raise ValueError(f"tau must be in (0, 1], got {tau}")
    if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
        raise ValueError("top-p needs finite, non-negative weights")
    ordered, order = torch.sort(weights, dim=-1, descending=True, stable=True)
    running = ordered.cumsum(dim=-1)
    counts = (running < tau * running[..., -1:]).sum(dim=-1) + 1
    kept = torch.arange(weights.shape[-1]) < counts[..., None]
    mask = torch.zeros_like(weights, dtype=torch.bool).scatter(-1, order, kept)
    return mask, counts


def select_top_k(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per row, every block whose score reaches the k-th largest; ties at the k-th value are all kept.

    The rule of ``block_topk_routing``. Returns the bool mask and the kept count per row, which can exceed ``k``.
    """
    if not 1 <= k <= scores.shape[-1]:
        raise ValueError(f"k must be in [1, {scores.shape[-1]}], got {k}")
    kth = scores.topk(k, dim=-1).values[..., -1:]
    mask = scores >= kth
    return mask, mask.sum(dim=-1)


def select_blocks(
    scores: torch.Tensor, tau: float | None = None, top_k: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pre-pass step 4: top-p when ``tau`` is given, top-k when ``top_k`` is given."""
    if (tau is None) == (top_k is None):
        raise ValueError("give exactly one of tau and top_k")
    if tau is not None:
        return select_top_p(scores, tau)
    return select_top_k(scores, top_k)


def block_mask_prepass(
    q: torch.Tensor,
    k: torch.Tensor,
    mode: str,
    block_size: int,
    cell_size: int = 16,
    tau: float | None = None,
    top_k: int | None = None,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The whole pre-pass: block scores of ``mode``, then the selection. Returns the bool mask and the kept counts."""
    return select_blocks(block_scores(q, k, mode, block_size, cell_size, dtype), tau, top_k)


def expand_block_mask(mask: torch.Tensor, factor: int) -> torch.Tensor:
    """The same mask on blocks ``factor`` times smaller: every bit becomes ``factor x factor`` bits."""
    return mask.repeat_interleave(factor, dim=-2).repeat_interleave(factor, dim=-1)


def block_sparse_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_mask: torch.Tensor,
    block_size: int,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """``softmax(Q K^T / sqrt(d) + M_S) V`` with ``M_S`` 0 on kept block pairs and -inf elsewhere, ``[H, N, d_v]``.

    One query block at a time: the largest temporary is ``[H, block_size, N]``.
    """
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    heads, rows, dim = q.shape
    _check_multiple(rows, block_size, "query length")
    _check_multiple(k.shape[1], block_size, "key length")
    if tuple(block_mask.shape) != (heads, rows // block_size, k.shape[1] // block_size):
        raise ValueError(f"block mask {tuple(block_mask.shape)} does not match q, k and block size {block_size}")
    block_mask = block_mask.bool()
    if not bool(block_mask.any(dim=-1).all()):
        raise ValueError("every query block must keep at least one key block")
    out = q.new_empty(heads, rows, v.shape[-1])
    k_t = k.transpose(-1, -2)
    for block in range(rows // block_size):
        span = slice(block * block_size, (block + 1) * block_size)
        kept = block_mask[:, block].repeat_interleave(block_size, dim=-1)
        m_s = q.new_zeros(kept.shape).masked_fill(~kept, -math.inf)
        scores = q[:, span] @ k_t / math.sqrt(dim) + m_s[:, None, :]
        out[:, span] = torch.softmax(scores, dim=-1) @ v
    return out


def dense_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, dtype: torch.dtype = torch.float64, chunk_rows: int = 128
) -> torch.Tensor:
    """``softmax(Q K^T / sqrt(d)) V``, ``[H, N, d_v]``, ``chunk_rows`` query rows at a time."""
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    heads, rows, dim = q.shape
    out = q.new_empty(heads, rows, v.shape[-1])
    k_t = k.transpose(-1, -2)
    for start in range(0, rows, chunk_rows):
        span = slice(start, start + chunk_rows)
        out[:, span] = torch.softmax(q[:, span] @ k_t / math.sqrt(dim), dim=-1) @ v
    return out
