# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The sparse index rows of a verify pass's n = k + 1 queries (SlotQSAIndexer._index_rows, P4) at long context, on the
host. Until TEN-149 the unseen-block mask copied the last-token row once per query (ttnn.repeat to [1, 1, n, width])
before the compare; on the device that repeat of a one-row TILE tensor runs row-major and stages the whole fp32 row in
L1 twice, 2 x 4 x width B: over L1 from width 262,144 (1M context), the Galaxy's 2026-11-29 warm-up failure. The
compare now broadcasts the row and the query column itself.

1. A pure torch emulation of the row selection (unseen mask, -inf, top-k with SENTINEL for missing blocks, the ratio
   expansion): today's repeat path and the broadcast path give the same tokens, bitwise, for n = 1 .. 4 at several
   widths, with rows that see fewer blocks than block_topk (SENTINEL) and blocks past the query (unseen).
2. The real _index_rows on the torch stand-in (tests/slot_attention_standin.py): the n-row call equals n single-row
   (decode) calls, bitwise, with a random block cache, at two widths; no repeat, one compare, and the same ops at every
   n (nothing in the index rows grows with n except the rows of the same tile row).
"""

import pytest
import torch

from models.demos.qwen38_flash_next.tests import slot_attention_standin as st
from models.demos.qwen38_flash_next.tests.slot_attention_standin import COLS, MAX_SEQ, RATIO, Dist
from models.demos.qwen38_flash_next.tt.qsa_indexer import SENTINEL
from models.demos.qwen38_flash_next.tt.slot_attention import verify_attention_rows

# ---------------------------------------------------------------------------------------- 1. pure torch emulation

EMU_RATIO = 4  # the model's compress_ratio
EMU_TOPK = 16  # block_topk of the emulation (the device: 512)


def _last_tokens(width, ratio=EMU_RATIO):
    """_block_last_tokens: the last token of blocks 0 .. width - 1, fp32 [1, 1, 1, width]."""
    return (ratio * torch.arange(width) + ratio - 1).float().reshape(1, 1, 1, width)


def _topk_expand(candidates, k, ratio):
    """topk_large_indices with expand_ratio (the stand-in's semantics): the k largest per row, ties to the lower index,
    SENTINEL where fewer than k are finite, each block's ratio tokens side by side."""
    order = torch.sort(candidates, dim=-1, descending=True, stable=True).indices[..., :k]
    finite = torch.gather(candidates, -1, order) > float("-inf")
    blocks = torch.where(finite, order, torch.tensor(SENTINEL))
    sentinel = blocks == SENTINEL
    return torch.cat([torch.where(sentinel, blocks, blocks * ratio + o) for o in range(ratio)], dim=-1)


def _select_repeat(scores, last, query, k=EMU_TOPK, ratio=EMU_RATIO):
    """Today's (pre-TEN-149) path: the last-token row repeated to the n query rows, then the compare with the column."""
    n = scores.shape[-2]
    rows = last.repeat(1, 1, n, 1) if n > 1 else last
    unseen = (rows > query).float()
    return _topk_expand(torch.where(unseen != 0, torch.tensor(float("-inf")), scores), k, ratio)


def _select_broadcast(scores, last, query, k=EMU_TOPK, ratio=EMU_RATIO):
    """The broadcast path: the [1, 1, 1, width] row against the [1, 1, n, 1] column in the compare itself."""
    unseen = (last > query).float()
    assert unseen.shape == scores.shape, (unseen.shape, scores.shape)
    return _topk_expand(torch.where(unseen != 0, torch.tensor(float("-inf")), scores), k, ratio)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
@pytest.mark.parametrize("width", [EMU_TOPK, 4 * EMU_TOPK, 1024, 8192])
def test_emulated_selection_same_tokens(n, width):
    """Repeat vs broadcast vs n single rows: the same tokens. Queries near the end of the width (most blocks seen, the
    last ones unseen), one row early (fewer than block_topk blocks seen: SENTINEL), scores with ties (small integers,
    relu'd: many zeros) as the device's bf16 top-k input has them."""
    g = torch.Generator().manual_seed(width * 10 + n)
    scores = torch.relu(torch.randint(-3, 8, (1, 1, n, width), generator=g).float())
    end = EMU_RATIO * width  # one past the last token the width covers
    query = (end - 1 - torch.arange(n) * 3).float().reshape(1, 1, n, 1)
    query[0, 0, 0, 0] = EMU_RATIO * (EMU_TOPK // 2) + 1  # sees block_topk / 2 blocks: the rest SENTINEL
    last = _last_tokens(width)
    want = _select_repeat(scores, last, query)
    got = _select_broadcast(scores, last, query)
    assert torch.equal(got, want)
    for i in range(n):
        one = _select_broadcast(scores[..., i : i + 1, :], last, query[..., i : i + 1, :])
        assert torch.equal(got[..., i : i + 1, :], one), f"row {i} differs from its single-row selection"
    early = got[0, 0, 0]
    assert int((early == SENTINEL).sum()) == EMU_RATIO * (EMU_TOPK - EMU_TOPK // 2), "the early row's missing blocks"
    if n > 1:  # a row near the end never selects a block past its own position
        visible = got[0, 0, 1][got[0, 0, 1] != SENTINEL]
        assert int(visible.max()) <= int(query[0, 0, 1, 0]) + EMU_RATIO - 1


# ------------------------------------------------------------------------------ 2. the real code on the stand-in


def _steps(indexer, positions, n, width):
    """The n input sets of a pass where every user takes every input: input t at positions + t."""
    active = torch.ones(COLS, dtype=torch.bool)
    return [st.decode_step(indexer, positions + t, active, width) for t in range(n)]


def _q_raw(n, seed):
    """Indexer queries [1, NHI, n, HDI] per chip (different per chip)."""
    g = torch.Generator().manual_seed(seed)
    return Dist(torch.randint(-4, 5, (COLS, 1, st.NHI, n, st.HDI), generator=g).float() / 4)


def _indexer(monkeypatch, seed):
    tt = st.TorchTT()
    st.patch_modules(monkeypatch, tt)
    idx = st.make_attention(seed).indexer
    g = torch.Generator().manual_seed(seed + 1)
    idx._block_cache.data.copy_(torch.randint(-4, 5, idx._block_cache.data.shape, generator=g).float() / 4)
    return tt, idx


SPARSE_WIDTHS = (16, MAX_SEQ // RATIO)  # above block_topk (10): scored; the second is the cache's whole width


@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("width", SPARSE_WIDTHS)
def test_index_rows_equal_single_rows(n, width, monkeypatch):
    """_index_rows over n rows == n decode-style single-row calls, bitwise: users near the end of the width (their
    last inputs see the latest blocks, the earlier ones not), one just past dense_rows, one below block_topk blocks
    (dense row out, SENTINEL in its sparse part)."""
    tt, idx = _indexer(monkeypatch, seed=n * 100 + width)
    end = RATIO * width
    positions = torch.tensor([end - n, end - n - 5, st.BUDGET + 4, 9])
    steps = _steps(idx, positions, n, width)
    rows = verify_attention_rows(steps, [], MAX_SEQ)
    q = _q_raw(n, seed=width + n)
    got = idx._index_rows(Dist(q.data.clone()), rows.qsa)
    assert got.shape == (1, 1, n, idx.cfg.index_width)
    for t, step in enumerate(steps):
        one = idx._index_rows(Dist(q.data[:, :, :, t : t + 1].clone()), step.qsa)
        assert torch.equal(got.data[:, :, :, t : t + 1], one.data), f"row {t} differs from its decode"


def _index_ops(monkeypatch, n):
    tt, idx = _indexer(monkeypatch, seed=7)
    width = MAX_SEQ // RATIO
    rows = verify_attention_rows(_steps(idx, torch.full((COLS,), RATIO * width - n), n, width), [], MAX_SEQ)
    tt.ops, tt.counts = 0, {}
    idx._index_rows(_q_raw(n, seed=n), rows.qsa)
    return tt.ops, dict(tt.counts)


def test_index_rows_no_repeat_same_ops_at_every_n(monkeypatch):
    """No copy of the last-token row per query (the op that overflowed L1 at width 262,144), one compare, and the n-row
    index rows take the decode's ops (n = 1) at every n, plus the query-major transpose of the fast scores."""
    ops = {n: _index_ops(monkeypatch, n) for n in (1, 2, 4)}
    for n, (count, counts) in ops.items():
        assert "repeat" not in counts, f"n = {n}: {counts}"
        assert counts["gt"] == 1, f"n = {n}: {counts}"
    # n > 1: the decode's ops plus the fast scores' query-major transpose of q (SlotQSAIndexer._fast_block_scores)
    assert ops[2][0] == ops[4][0] == ops[1][0] + 1, {n: c for n, (c, _) in ops.items()}
    assert ops[2][1].get("transpose", 0) == ops[1][1].get("transpose", 0) + 1, (ops[1][1], ops[2][1])
