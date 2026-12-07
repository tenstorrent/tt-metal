# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K5 CPU part (no device): ``ttnn/head_prune.py`` -- the pruned LM head's host model.  The pruned argmax must equal the full head's argmax restricted to the set, ties included, at every
B (rows 1..32) and every chip count; the per-chip row count comes from the set, not from 62,080."""
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn.head_prune import (
    HeadSet,
    build_set,
    coverage,
    masked_argmax,
    resolve_reference,
)

V = 4096
BS = (1, 2, 4, 8, 16, 32)


def _set(size=512, devices=4, seed=0, vocab=V):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randperm(vocab, generator=g)[:size].sort().values
    return HeadSet(ids, vocab, devices)


def test_validation(expect_error):
    ok = torch.arange(0, 512, dtype=torch.int64)
    HeadSet(ok, V)
    with expect_error(ValueError, match="strictly ascending"):
        HeadSet(torch.cat([ok[1:], ok[:1]]), V)
    with expect_error(ValueError, match="strictly ascending"):
        HeadSet(torch.cat([ok[:-1], ok[-2:-1]]), V)  # duplicate
    with expect_error(ValueError, match="multiple of devices x tile"):
        HeadSet(ok[:500], V)
    with expect_error(ValueError, match="lie in"):
        HeadSet(ok + V, V)
    with expect_error(ValueError, match="int64"):
        HeadSet(ok.int(), V)


def test_per_chip_comes_from_the_set_and_the_split_is_contiguous_and_complete():
    for size, devices in ((512, 4), (16384, 4), (256, 2), (128, 1)):
        hs = _set(size, devices, vocab=262144)
        assert hs.per_chip == size // devices
        chunks = [hs.chip_ids(c) for c in range(devices)]
        assert torch.equal(torch.cat(chunks), hs.ids) and all(
            int(a[-1]) < int(b[0]) for a, b in zip(chunks, chunks[1:])
        )
        loc = torch.arange(hs.per_chip)
        assert all(torch.equal(hs.to_global(c, loc), chunks[c]) for c in range(devices))


def test_contains_and_row_of():
    hs = _set()
    outside = torch.tensor([t for t in range(V) if t not in set(hs.ids.tolist())][:50])
    assert hs.contains(hs.ids).all() and not hs.contains(outside).any()
    assert torch.equal(hs.row_of(hs.ids), torch.arange(hs.size)) and (hs.row_of(outside) == -1).all()
    assert hs.contains(torch.tensor([V - 1, 0])).shape == (2,)  # beyond the last id: no index error


def test_digest_identifies_ids_vocab_and_chips(tmp_path, expect_error):
    hs = _set()
    assert _set().digest == hs.digest and _set(seed=1).digest != hs.digest
    assert HeadSet(hs.ids, V + 1, 4).digest != hs.digest and HeadSet(hs.ids, V, 2).digest != hs.digest
    p = tmp_path / "s.pt"
    hs.save(p, meta=dict(src="x"))
    again = HeadSet.load(p)
    assert torch.equal(again.ids, hs.ids) and again.digest == hs.digest
    d = torch.load(p, weights_only=False)
    d["ids"] = d["ids"].clone()
    d["ids"][3] += 1  # still ascending, but not the stamped set
    torch.save(d, p)
    with expect_error(ValueError, match="digest"):
        HeadSet.load(p)


def test_build_set_order_always_counts_prior():
    counts = torch.zeros(V, dtype=torch.int64)
    counts[[1000, 1001, 1002, 1003]] = torch.tensor([5, 9, 9, 1])
    hs = build_set(counts, 128, V, always=[7, 8, 1003, 7])
    ids = set(hs.ids.tolist())
    assert hs.size == 128 and {7, 8, 1003, 1000, 1001, 1002} <= ids  # always, then every counted id
    assert ids == set(range(124)) | {
        1000,
        1001,
        1002,
        1003,
    }  # the 122 free slots go to the lowest free ids (the prior): 0..123 (7 and 8 are already in)
    # counts decide when the budget is short: 130 candidates, room for 128 -> the two least frequent counted ids lose
    c2 = torch.zeros(V, dtype=torch.int64)
    c2[2000:2130] = torch.arange(1, 131)
    hs2 = build_set(c2, 128, V)
    assert set(hs2.ids.tolist()) == set(range(2002, 2130))
    tie = torch.zeros(V, dtype=torch.int64)
    tie[[500, 300, 400]] = 3
    assert set(build_set(tie, 128, V, always=range(126)).ids.tolist()) >= {300, 400}  # equal counts: the lower id first


def test_build_set_rejects(expect_error):
    with expect_error(ValueError, match="exceed"):
        build_set(torch.zeros(V, dtype=torch.int64), 128, V, always=range(200))
    with expect_error(ValueError, match="counts must be"):
        build_set(torch.zeros(V - 1, dtype=torch.int64), 128, V)


def test_coverage():
    hs = _set()
    toks = torch.cat([hs.ids[:90], torch.tensor([t for t in range(V) if t not in set(hs.ids.tolist())][:10])])
    assert coverage(hs, toks) == pytest.approx(0.9) and coverage(hs, toks.reshape(10, 10)) == pytest.approx(0.9)


@pytest.mark.parametrize("devices", (1, 2, 4))
@pytest.mark.parametrize("B", BS)
def test_pruned_argmax_equals_the_full_argmax_restricted_to_the_set(B, devices):
    hs = _set(size=256 * devices, devices=devices, seed=B)
    g = torch.Generator().manual_seed(100 + B)
    logits = (torch.randn(B, V, generator=g) * 2).bfloat16().float()  # bf16 grid
    pruned = logits[:, hs.ids]  # what the pruned head computes: the set's columns, chips side by side
    assert torch.equal(resolve_reference(pruned, hs), masked_argmax(logits, hs))


@pytest.mark.parametrize("B", BS)
def test_exact_ties_resolve_to_the_lowest_id_like_the_full_head(B):
    hs = _set(size=512, devices=4, seed=3)
    logits = torch.full((B, V), -5.0)
    # every row: the SAME maximum on two chips and twice inside one chip
    for r in range(B):
        a, b, c = hs.chip_ids(3)[r], hs.chip_ids(1)[r], hs.chip_ids(1)[r + 40]
        logits[r, [int(a), int(b), int(c)]] = 7.0
    want = masked_argmax(logits, hs)
    assert torch.equal(resolve_reference(logits[:, hs.ids], hs), want)
    assert all(
        int(w) == int(hs.chip_ids(1)[r]) for r, w in enumerate(want)
    )  # chip 1 (lower) wins, its first local index


def test_a_token_outside_the_set_never_wins():
    hs = _set()
    out = next(t for t in range(V) if not bool(hs.contains(torch.tensor([t]))))
    logits = torch.randn(4, V)
    logits[:, out] = 1e3
    got = resolve_reference(logits[:, hs.ids], hs)
    assert (got != out).all() and hs.contains(got).all()


class _Src:
    """``DictSource`` twin: ``tensor_rows`` of a [vocab, hidden] weight."""

    def __init__(self, w):
        self.w = w

    def tensor_rows(self, name, indices):
        return self.w[indices]


def test_pruned_shard_is_the_selected_columns_of_the_full_shard():
    H = 64
    w = torch.randn(V, H).bfloat16()
    hs = _set(size=512, devices=4)
    for chip in range(4):
        shard = hs.lm_head_shard(_Src(w), chip)
        assert shard.shape == (H, hs.per_chip) and shard.is_contiguous()
        assert torch.equal(shard, w[hs.chip_ids(chip)].t())
    full = HeadSet(torch.arange(V), V, 4)  # the full set = today's vocab-parallel shards (rows c*V/4 ..)
    assert torch.equal(full.lm_head_shard(_Src(w), 2), w[2 * (V // 4) : 3 * (V // 4)].t())
    x = torch.randn(3, H).bfloat16()
    full_logits = x.float() @ w.float().t()
    pruned = torch.cat([x.float() @ hs.lm_head_shard(_Src(w), c).float() for c in range(4)], dim=1)
    assert torch.allclose(
        pruned, full_logits[:, hs.ids], rtol=1e-5, atol=1e-5
    )  # column j of the pruned logits = token ids[j] (the rows are the same bytes; the dot order of a differently shaped matmul is not pinned on the host)
