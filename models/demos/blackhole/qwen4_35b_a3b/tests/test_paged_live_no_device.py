# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, P1 audit D-456 items 1 and 2: REQUEST liveness in the paged feeds (the server's idle lanes sit inside the static lane count, at PARK_POS, with no pages / released pages / pages that are reserved but whose request
is not decoding yet) and one row map per DP pair (a different shuffle per pair: an identity gate cannot see pair 1 using pair 0's pages)."""

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.tests.test_kv_rows_no_device import (
    CTX,
    KV,
    PARK,
    classify,
    rope,
    shape,
    split_rows,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.host_feed import SUPPORTED, LaneTables
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PairPool, reserved_pages

PARK_POS = 0  # server/adapter.py
USERS, RPU = 4, 2


def pool_with(seed, reserve=(), tokens=700):
    pool = PairPool(reserved_pages(USERS) + USERS * (CTX // PAGE) + 4, USERS, CTX // PAGE, reserved_pages(USERS))
    np.random.default_rng(seed).shuffle(pool.free)
    for lane in reserve:
        pool.reserve(lane, tokens)
    return pool


def lane_pos(active_pos):
    """per-lane positions of the 1x4 mesh: every user inside the live count; idle users at PARK_POS (rows PARK_POS, PARK_POS + 1 as the adapter feeds), live ones at their position"""
    return [PARK_POS + r if p is None else p + r for p in active_pos for r in range(RPU)]


def builders(rm, ks_k=None):
    s = shape(USERS, rowmap=rm, pad_to=2112 if ks_k else 0)
    si = qs.StepInputs(s, 0, *rope(), USERS, RPU)
    ks = ksp.KSplit(lanes=USERS * RPU, k=ks_k) if ks_k else None
    return si, LaneTables(si, SUPPORTED, ks=ks)


def feeds(rm, lp, ks_k=None):
    """the vectorised feed, and (K=1) the python reference ``host_lanes`` and the draft pass ``host_lanes_draft`` (which must treat idle lanes alike)"""
    si, fast = builders(rm, ks_k)
    out = {"fast": fast(lp)}
    if not ks_k:
        out["ref"] = si.host_lanes(lp)
        out["draft"] = si.host_lanes_draft(lp, 1)
    return out


@pytest.mark.parametrize("ks_k", [None, 2])
def test_idle_lanes_without_pages_do_not_crash_and_write_only_park_rows(ks_k):
    """the first warmup round: every lane idle at PARK_POS, no page mapped anywhere"""
    rm = PagedRows(pool_with(1), CTX)
    rm.set_live(np.zeros(USERS, dtype=bool))
    for name, h in feeds(rm, lane_pos([None] * USERS), ks_k).items():
        mt = split_rows(h["mt_row"])[: USERS * RPU]
        assert (classify(rm, mt)[0] == PARK).all(), name
        assert len(set(mt.tolist())) == USERS, name  # one distinct park row per user
        fill = split_rows(h["fill"])
        keep = split_rows(h["keep_bits"])
        real = fill[(fill != qs.SENT) & (keep == 0)]
        assert (real == rm.zero).all(), name  # an idle lane selects only the zero row


def test_released_lane_and_reserved_but_not_live_lane_write_park_rows_and_keep_their_pages_intact():
    pool = pool_with(2, reserve=(0, 1, 2))
    pool.release(2)  # lane 2: released (mapped 0)
    rm = PagedRows(pool, CTX)
    live = np.array([True, False, False, False])  # lane 1: pages reserved, its request is not decoding yet
    rm.set_live(live)
    lp = lane_pos([500, None, None, None])
    owned1 = set(int(r) for r in rm.pool.table[1, : pool.mapped[1]])  # page ids
    for name, h in feeds(rm, lp).items():
        mt = split_rows(h["mt_row"])[: USERS * RPU]
        kind, lane, off = classify(rm, mt)
        if name == "draft":  # the live user's draft rows are its own draft page
            assert (kind[:2] == 2).all() and (lane[:2] == 0).all(), name
        else:
            assert (kind[:2] == KV).all() and (lane[:2] == 0).all() and off[:2].tolist() == [500, 501], name
        assert (kind[2:] == PARK).all(), name  # users 1..3: park rows, NEVER rows 0-1 of lane 1's own page
        assert not {int(r) // PAGE for r in mt[2:]} & owned1, name
    # the live lane keeps its rows: its fill tail (positions 500 -> block 125, tail of 1 token) is a data row of lane 0
    fast = feeds(rm, lp)["fast"]
    fill, keep = split_rows(fast["fill"]).reshape(32, -1), split_rows(fast["keep_bits"]).reshape(32, -1)
    tail = fill[0][(fill[0] != qs.SENT) & (keep[0] == 0)]
    k, lane, off = classify(rm, tail)
    assert (k == KV).all() and (lane == 0).all() and off.tolist() == [500]


def test_liveness_defaults_to_every_lane_and_static_ignores_it():
    pool = pool_with(3, reserve=(0, 1, 2, 3))
    rm = PagedRows(pool, CTX)
    assert rm.active(np.arange(USERS)).all()
    rm.set_live([True, False, True, True])
    assert rm.active(np.arange(USERS)).tolist() == [True, False, True, True]
    pool.release(0)  # released: not active whatever the flag says
    assert rm.active(np.arange(USERS)).tolist() == [False, False, True, True]
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import StaticRows

    assert StaticRows(CTX).active(np.arange(USERS)).all()


def test_two_pairs_with_different_shuffles_get_their_own_tables():
    """pair p's feed must follow pair p's page table (one rm per pair); pair 1 built from pair 0's map would select pair 0's physical rows"""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.paged_kv import PagedKV

    pk = PagedKV(h=USERS, pool_users=USERS, ctx=CTX, shuffle_seeds=(11, 12))
    for lane in range(2 * USERS):
        pk.reserve(lane, 900)
    pk.set_live(np.ones(2 * USERS, dtype=bool))
    assert not np.array_equal(pk.pools[0].table, pk.pools[1].table)  # the pairs really differ
    lp = lane_pos([300, 301, 302, 303])
    host = {}
    for p in (0, 1):
        si = qs.StepInputs(shape(USERS, rowmap=pk.rowmaps[p]), 0, *rope(), USERS, RPU)
        host[p] = LaneTables(si, SUPPORTED)(lp)
    mt0, mt1 = split_rows(host[0]["mt_row"])[:8], split_rows(host[1]["mt_row"])[:8]
    assert not np.array_equal(mt0, mt1)
    for p, mt in ((0, mt0), (1, mt1)):
        k, lane, off = classify(pk.rowmaps[p], mt)
        assert (k == KV).all() and (lane == np.arange(8) // RPU).all() and off.tolist() == lp
        assert (mt == pk.rowmaps[p].rows(np.arange(8) // RPU, np.array(lp))).all()
        other = pk.rowmaps[1 - p].rows(np.arange(8) // RPU, np.array(lp))
        assert not np.array_equal(mt, other)  # a feed from the OTHER pair's map is detectably different
