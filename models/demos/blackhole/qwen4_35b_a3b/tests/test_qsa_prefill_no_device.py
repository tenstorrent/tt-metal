# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-qsa C2 (QSA prefill): host-side logic of ``ttnn/qsa_prefill.py`` (no device). Run with ``--noconftest`` and TT_VISIBLE_DEVICES unset."""
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_prefill as qp

SENT, COLS = 0xFFFFFFFF, qp.BLK_COLS


def test_plan_pieces_divide_the_cache_and_cover_the_slab():
    for cache_rows in (
        9728,
        17408,
        33792,
        512,
    ):  # 16 users x block_rows for ctx 2304 / 4224 / 8320, and the ring (16 x 32)
        for rows in range(32, 2209, 32):
            pieces = qp.plan_pieces(cache_rows, rows)
            assert sum(z for _, z in pieces) == rows
            assert all(cache_rows % z == 0 and z % 32 == 0 for _, z in pieces)
            assert [o for o, _ in pieces] == [sum(z for _, z in pieces[:i]) for i in range(len(pieces))]


def test_ring_sources_match_a_token_by_token_ring():
    for m in range(4):  # open-block head length (p0 % 4)
        for t in list(range(1, 12)) + [64, 1018]:
            n = m + t
            old = [("old", s) for s in range(4)]
            ring = list(
                old
            )  # symbolic: the previous ring's slot s holds "old s"; the head rows are the previous keys of positions 0..m-1 of the block
            for i in range(m):
                ring[i] = ("r", i)  # previous chunk wrote these (they ARE the head rows of R)
            for i in range(m, n):  # chunk tokens, one by one: position 4 * (p0 // 4) + i -> slot i % 4
                ring[i % 4] = ("r", i)
            assert qp.ring_sources(n) == ring, (m, t)


def _expected_tokens(p, chosen_blocks, ratio=4):
    cb = (p + 1) // ratio
    return {j for j in range(p + 1) if j // ratio in chosen_blocks or j >= ratio * cb}


def test_sparse_mask_pipeline_equals_the_selection_semantics():
    """Block ids (sentinel for invalid picks) -> & 4095, + the open block, BIG scatter, x4 expand, + cmb == {selected complete blocks} + tail, causal."""
    g = torch.Generator().manual_seed(1)
    ratio, topk, lk = 4, 8, 512
    for p0, tp in ((0, 64), (37, 100), (201, 60), (400, 112)):
        cb, cmb = qp.sparse_mask_inputs(p0, tp, lk, ratio)
        assert cmb.shape == (tp, lk)
        zeros = torch.zeros(tp, COLS)
        for i in range(tp):
            p = p0 + i
            c = int(cb[i])
            picks = torch.randperm(c, generator=g)[: min(topk, c)] if c else torch.empty(0, dtype=torch.long)
            ids = torch.full((topk,), SENT, dtype=torch.int64)
            ids[
                : len(picks)
            ] = picks  # topk_large_indices: -inf picks (fewer than topk visible blocks) come back as the sentinel
            ids = torch.cat([ids & (COLS - 1), torch.tensor([c])])  # bitwise_and(ids, 4095) + the query's open block
            bm = zeros[i].clone()
            bm[ids] = qp.BIG  # scatter (src = BIG)
            bm = bm[: lk // ratio].repeat_interleave(ratio)  # block -> its tokens
            mask = bm + cmb[i]
            allowed = set((mask == 0).nonzero().flatten().tolist())
            assert allowed == _expected_tokens(p, set(picks.tolist()), ratio), (p0, i)
            assert float(mask.max()) <= 0.0 and float(mask.min()) >= -2 * qp.BIG


def test_dense_limit_is_the_budget():
    # a query at position p sees (p + 1) // 4 complete blocks; the budget keeps 512: every visible token is selected iff p + 1 <= 2051
    assert max(p for p in range(4096) if (p + 1) // 4 <= 512) + 1 == qp.DENSE_CTX
