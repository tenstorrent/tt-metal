# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: what the paged-IDX decode path does with MASKED top-k ids (the TK2 question: a SHORT lane's never-written score columns come out of the two-stage top-k as SENT 0xFFFFFFFF).

The consumers of the top-k ids tensor ``T["ids"]`` are the remap (``PagedKV.remap`` = one ``ttnn.gather`` of the persistent block map by the id, an L1 element read) and ``select_row`` = ``((ids << 2) + block_offsets)`` concatenated
with the sentinel pad, ``& keep_bits | fill`` (``QsaChipStock.select_row``; ``ksplit.selection_ref`` is its host reference).  ``keep_bits`` is SENT for the first ``4 * min(cb, topk)`` columns (the complete blocks of the lane) and 0
beyond, so the value of an id in a slot >= min(cb, topk) never reaches the selection; the ids in the live slots are < cb.  This pins that on the REAL host tables (``StepInputs.host_lanes`` on a paged row map): the selection
and the sparse attention it feeds are bit-equal whatever the masked slots hold (SENT, zeros, in-range block ids of the unwritten columns, random words), and equal to the dense attention over the same tokens for a lane
whose blocks all fit (cb <= topk).  The S1.v2 per-lane chunk bound is not in this tree: its floor (``bound >= every valid_rows``) is the other half of the contract and is pinned by ``test_paged_idx_feeds_no_device``.

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml python -m pytest --confcutdir=tests tests/test_paged_idx_masked_ids_no_device.py
"""

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PairPool, reserved_pages

SENT = 0xFFFFFFFF
U32 = 0xFFFFFFFF
CTX = 4224
USERS, LIVE, RPU = 4, 4, 2
LANE_POS = [
    3,
    40,
    255,
    700,
    1023,
    2047,
    2100,
    4000,
]  # cb = 1, 10, 64, 175, 256, 512, 525, 1000: short lanes, exactly topk, beyond topk
LAYOUTS = ("sent", "zeros", "inrange", "random")


def mk(seed=0):
    g = torch.Generator().manual_seed(seed)
    cos, sin = torch.randn(CTX, 64, generator=g), torch.randn(CTX, 64, generator=g)
    pool = PairPool(reserved_pages(USERS) + USERS * (CTX // PAGE) + 40, USERS, CTX // PAGE, reserved_pages(USERS))
    np.random.default_rng(seed).shuffle(pool.free)
    for lane in range(USERS):
        pool.reserve(lane, CTX - 8)
    rm = PagedRows(pool, CTX)
    shape = qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, USERS, CTX, 0, rm)
    return pool, rm, qs.StepInputs(shape, 0, cos, sin, LIVE, RPU)


def logical_to_physical_block(pool, user, ids):
    """The persistent block map: logical block b of the lane -> table[b >> 5] * 32 + (b & 31)."""
    return pool.table[user, ids // 32].astype(np.int64) * 32 + ids % 32


def topk_ids(pool, user, cb, topk, layout, lane, seed=1):
    """The [topk] ids a lane's top-k returns, ALREADY remapped to physical blocks: live slots j < min(cb, topk) = a permutation of the lane's best blocks (here: random distinct logical ids < cb, in score order), then the
    masked slots as the layout says (they are the remap of whatever the top-k returned, SENT included: the gather reads an element of the table row, any 32-bit word comes back).
    """
    live = min(cb, topk)
    rng, junk = np.random.default_rng((seed, 1, lane)), np.random.default_rng(
        (seed, 2, lane)
    )  # the live ids do not depend on the layout
    ids = np.zeros(topk, dtype=np.int64)
    ids[:live] = logical_to_physical_block(pool, user, rng.permutation(cb)[:live])
    rest = topk - live
    ids[live:] = {
        "sent": np.full(rest, SENT, dtype=np.int64),
        "zeros": np.zeros(rest, dtype=np.int64),
        "inrange": junk.integers(
            0, pool.n_pages * 32, size=rest
        ),  # the NEG columns of an unbounded scorer: real block ids of other / unmapped pages
        "random": junk.integers(0, 1 << 32, size=rest, dtype=np.int64),
    }[layout]
    return ids


def select_row(ids, offs, keep, fill, sel_width):
    """``QsaChipStock.select_row`` in uint32 arithmetic: ids [R, topk] physical blocks -> [R, sel_width] token rows."""
    rep = ((ids << 2) & U32).repeat(4, axis=1)  # repeat_interleave(4, dim=3)
    exp = (rep + offs) & U32
    tmpl = np.concatenate([exp, np.full((ids.shape[0], sel_width - exp.shape[1]), SENT, dtype=np.int64)], axis=1)
    return (tmpl & keep) | fill


def tables(layout, seed=1):
    pool, rm, si = mk()
    s, h = si.s, si.host_lanes(LANE_POS)
    keep = h["keep_bits"][0].reshape(32, -1).to(torch.int64).numpy()
    fill = h["fill"][0].reshape(32, -1).to(torch.int64).numpy()
    offs = qs.block_offsets_host(s, 0, RPU).numpy()  # paged: block base 0
    ids = np.zeros((32, s.topk), dtype=np.int64)
    for k, p in enumerate(LANE_POS):
        ids[k] = topk_ids(pool, k // RPU, (p + 1) // s.ratio, s.topk, layout, k, seed)
    return pool, rm, s, keep, fill, offs, ids


@pytest.mark.parametrize("layout", LAYOUTS)
def test_selection_does_not_depend_on_the_masked_slots(layout):
    pool, rm, s, keep, fill, offs, ids = tables(layout)
    ref_ids = tables("sent")[-1]  # same live ids (same seed), SENT beyond
    got = select_row(ids, offs, keep, fill, s.sel_width)
    ref = select_row(ref_ids, offs, keep, fill, s.sel_width)
    assert np.array_equal(got, ref), "a masked top-k slot changed the selection"
    # and the ids ARE exercised: the live slots reach the selection, the masked ones are replaced by fill
    for k, p in enumerate(LANE_POS):
        cb = (p + 1) // s.ratio
        done = s.ratio * min(cb, s.topk)
        want_live = ((ids[k, : done // s.ratio] << 2)[:, None] + np.arange(s.ratio)).reshape(-1)
        assert np.array_equal(got[k, :done], want_live), (k, p)
        assert np.array_equal(got[k, done:], fill[k, done:]), (
            k,
            p,
        )  # the tail tokens of the open block, SENT elsewhere
        live_tail = (p + 1) - s.ratio * cb
        assert (got[k, done + live_tail :] == SENT).all()


@pytest.mark.parametrize("layout", LAYOUTS)
def test_attention_over_the_selection_equals_dense_for_a_lane_whose_blocks_all_fit(layout):
    """sparse attention over ``selection_row`` (SENT entries skipped) == dense attention over the lane's tokens 0..p when cb <= topk, whatever the masked top-k slots hold."""
    pool, rm, s, keep, fill, offs, ids = tables(layout)
    sel = select_row(ids, offs, keep, fill, s.sel_width)
    rng = np.random.default_rng(2)
    v_dim, w = 8, 16
    kv = torch.from_numpy(rng.normal(size=(pool.n_pages * PAGE, w)))
    q = torch.from_numpy(rng.normal(size=(2, 32, w)))
    scale = w**-0.5
    for k, p in enumerate(LANE_POS):
        cb = (p + 1) // s.ratio
        if cb > s.topk:
            continue  # a sparse lane: only the invariance above applies
        user = k // RPU
        out = ksplit.sdpa_ref(q, kv, torch.from_numpy(sel[:32] & U32), v_dim, scale)[:, k]
        dense_sel = torch.from_numpy(rm.rows(user, np.arange(p + 1)).astype(np.int64))[None]
        dense = ksplit.sdpa_ref(q[:, k : k + 1], kv, dense_sel, v_dim, scale)[:, 0]
        assert torch.allclose(out, dense, atol=1e-12), (layout, k, p)


def test_remap_hazard_is_confined_to_masked_slots_the_tk2_case():
    """TK2 on a SHORT lane (bound 256 columns, the lane holds 200 blocks): slots [200, 512) come out as SENT (or any word); only slots < min(cb, topk) are live ids and they are < cb."""
    pool, rm, s, keep, fill, offs, ids = tables("sent")
    k, p = 3, 700  # cb = 175
    cb = (p + 1) // s.ratio
    live = min(cb, s.topk)
    assert cb < 256 and (ids[k, live:] == SENT).all() and (ids[k, :live] < pool.n_pages * 32).all()
    assert (keep[k, : s.ratio * live] == SENT).all() and (keep[k, s.ratio * live :] == 0).all()
    sel = select_row(ids, offs, keep, fill, s.sel_width)
    own = set(rm.rows(k // RPU, np.arange(p + 1)).tolist())
    assert (
        set(np.unique(sel[k][sel[k] != SENT]).tolist()) <= own
    )  # every selected row is a token of THIS lane at or below its position
