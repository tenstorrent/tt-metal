# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the per-round host feeds of the paged index scorer (QWEN4_PAGED_IDX, slice 1b): ``valid_rows`` (complete blocks per pool lane row) and ``bound`` (columns in use), next to the writer's ``it_tile``;
the first feed of a QSA layer carries them too (the reference ``host_lanes`` has no counterpart).

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml python -m pytest --confcutdir=tests tests/test_paged_idx_feeds_no_device.py
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import host_feed
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx as pi
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.host_feed import LaneTables
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PairPool, reserved_pages

CTX = 4224


def mk(users, live, rpu, row0=0, seed=0):
    g = torch.Generator().manual_seed(seed)
    cos, sin = torch.randn(CTX, 64, generator=g), torch.randn(CTX, 64, generator=g)
    pool = PairPool(reserved_pages(users) + users * (CTX // PAGE) + 40, users, CTX // PAGE, reserved_pages(users))
    np.random.default_rng(seed).shuffle(pool.free)
    for lane in range(users):
        pool.reserve(lane, CTX - 8)
    rm = PagedRows(pool, CTX)
    shape = qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, users, CTX, 0, rm)
    return pool, rm, qs.StepInputs(shape, row0, cos, sin, live, rpu)


@pytest.mark.parametrize("users,live,rpu", [(4, 2, 2), (4, 4, 2), (8, 3, 1), (8, 8, 1)])
def test_valid_rows_are_complete_blocks_per_lane_and_zero_for_dead_lanes(users, live, rpu):
    pool, rm, si = mk(users, live, rpu)
    lt = LaneTables(si, host_feed.PIDX_NAMES)
    pool.release(0) if live > 1 else None  # an inactive lane: no blocks
    rm.set_live(np.array([pool.mapped[u] > 0 for u in range(users)]))
    rng = np.random.default_rng(5)
    for _ in range(6):
        lp = rng.integers(0, CTX - 2, size=live * rpu)
        out = lt(lp.tolist())
        vr, dt, lay = out["valid_rows"]
        assert (
            vr.shape == (users * rpu, 1)
            and vr.dtype == torch.uint32
            and (dt, lay) == (ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        )
        for lane in range(users * rpu):
            alive = lane < live * rpu and bool(rm.active(np.array([lane // rpu]))[0])
            want = (int(lp[lane]) + 1) // 4 if alive else 0
            assert int(vr[lane, 0]) == want, (lane, alive)
        bd, bdt, blay = out["bound"]
        cbmax = int(vr.to(torch.int64).max())
        assert bd.shape == (1, 1) and (bdt, blay) == (ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        assert int(bd[0, 0]) == min(max(cbmax, pi.MIN_BOUND), pi.s1_width(si.s.block_rows))  # floored, capped
        assert int(bd[0, 0]) >= cbmax  # the scorer's contract: bound >= every valid_rows


def test_bound_floor_and_cap():
    pool, rm, si = mk(4, 2, 2)
    lt = LaneTables(si, {"bound"})
    assert int(lt([3, 3, 3, 3])["bound"][0][0, 0]) == pi.MIN_BOUND  # short rows: the floor
    top = CTX - 3
    assert int(lt([top] * 4)["bound"][0][0, 0]) == min((top + 1) // 4, pi.s1_width(si.s.block_rows))


def test_used_inputs_adds_exactly_the_paged_index_names():
    base = dict(fused=True, idx_tail=True, idx_fast=True, kv_mode="row", seg_mask=True, mask_out=False)
    off = host_feed.used_inputs(SimpleNamespace(**base))
    on = host_feed.used_inputs(SimpleNamespace(**base, pidx=object()))
    assert on - off == {"it_tile", "valid_rows", "bound"} and off <= on
    assert host_feed.used_inputs(SimpleNamespace(**base, pidx=None)) == off


def test_first_feed_carries_the_paged_index_inputs():
    """``QsaShard._lane_tables`` before the tables exist returns the reference ``host_lanes`` PLUS the paged-index names (they must exist before any trace capture); without pidx it returns ``host_lanes`` itself."""
    pool, rm, si = mk(4, 2, 2)
    sh = object.__new__(L.QsaShard)
    sh._tables_created, sh._fast_tables = False, None
    sh.chain = SimpleNamespace(pidx=None)
    assert sh._lane_tables(si, None) == si.host_lanes  # flag off: the reference call itself
    sh.chain = SimpleNamespace(pidx=object())
    feed = sh._lane_tables(si, None)
    d = feed([5, 6, 700, 701])
    ref = si.host_lanes([5, 6, 700, 701])
    assert set(d) == set(ref) | {"it_tile", "valid_rows", "bound"}
    for k in ref:  # the reference tables are untouched
        assert torch.equal(d[k][0], ref[k][0]), k
    assert d["valid_rows"][0].flatten()[:4].tolist() == [1, 1, 175, 175]


def test_round_start_refreshes_the_index_table_after_the_block_table_and_only_with_the_flag():
    """``MtpV2Model._paged_round_start`` (outside any trace): freeze + refresh the block table, then the index table; nothing extra without the flag."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import MtpV2Model

    log = []
    pg = SimpleNamespace(
        freeze=lambda: log.append("pg.freeze"),
        table=SimpleNamespace(refresh=lambda: log.append("pg.table.refresh")),
        snapshot=lambda: 0,
    )
    m = object.__new__(MtpV2Model)
    m.paged, m.pidx = pg, None
    m._paged_round_start(None)
    assert log == ["pg.freeze", "pg.table.refresh"]
    log.clear()
    m.pidx = SimpleNamespace(freeze=lambda: log.append("pidx.freeze"), refresh=lambda: log.append("pidx.refresh"))
    m._paged_round_start(None)
    assert log == ["pg.freeze", "pg.table.refresh", "pidx.freeze", "pidx.refresh"]
