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


def expect(exc, pattern):
    return pytest.raises(exc, match=pattern)  # allow-pytest.raises: no repo-level fixture under --confcutdir


def _wire_rig(pidx_on: bool, foreign_layer: int | None = None):
    """A ``MtpV2Model`` shell (no device) whose 10 trunk + 1 draft QSA layers are fakes: ``_wire_paged`` is the code under test; ``BlockMapTable`` / ``IdxTable`` / ``phase`` are recorded."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2 as M

    log = []
    pg = SimpleNamespace(h=2, n_pages=762, pool_users=4, pairs=2)
    pg.attach = lambda ch: log.append(("pg.attach", ch.name))
    pidx = (
        SimpleNamespace(
            n_pages=762, table=SimpleNamespace(width=288), attach=lambda ch: log.append(("pidx.attach", ch.name))
        )
        if pidx_on
        else None
    )
    mixes = []
    for i in range(11):
        ch = SimpleNamespace(name=f"c{i}", pidx=pidx if i != foreign_layer else object())
        mixes.append(
            SimpleNamespace(
                kind="qsa",
                mix=SimpleNamespace(paged=pg, chain=ch, shape=SimpleNamespace(block_rows=4064), row0=0, rpu=2),
            )
        )
    m = object.__new__(M.MtpV2Model)
    m.paged, m.pidx, m.h, m.pairs, m.mesh = pg, pidx, 2, [0, 1], "mesh"
    m.v2 = SimpleNamespace(pd="pd")
    m.layers, m.draft = mixes[:10], SimpleNamespace(layer=mixes[10])
    return M, m, log


@pytest.mark.parametrize("on", [False, True])
def test_wire_paged_pads_the_block_map_and_attaches_the_pool_to_every_chain(on, monkeypatch):
    M, m, log = _wire_rig(on)
    monkeypatch.setattr(M, "BlockMapTable", lambda *a, **k: log.append(("block_map", a[2:5], k)))
    monkeypatch.setattr(M.paged_idx, "IdxTable", lambda *a, **k: log.append(("idx_table", a[2:5], k)))
    monkeypatch.setattr(M, "phase", lambda name, **kw: log.append(("phase", name, kw)))
    m._wire_paged()
    width = pi.s1_width(4064) if on else 4064
    assert width != 4064 or not on  # 4064 is not a whole number of 256-column chunks: the padding is real
    bm = [e for e in log if e[0] == "block_map"]
    assert len(bm) == 1 and bm[0][1] == (0, 2, width) and bm[0][2] == dict(pd="pd", pairs=[0, 1])
    attach = [e for e in log if e[0] == "pidx.attach"]
    assert [e[1] for e in attach] == ([f"c{i}" for i in range(11)] if on else [])
    assert len([e for e in log if e[0] == "pg.attach"]) == 11
    assert [e[0] for e in log].count("idx_table") == (1 if on else 0)
    if on:
        it = [e for e in log if e[0] == "idx_table"][0]
        assert it[1] == (0, 2, 4064) and it[2] == dict(
            pd="pd", pairs=[0, 1]
        )  # the table takes block_rows and pads itself
    # the index table is built AFTER the block map and BEFORE the first pool attach (both before freeze)
    order = [e[0] for e in log if e[0] in ("block_map", "idx_table", "pidx.attach")]
    assert order == (["block_map", "idx_table"] + ["pidx.attach"] * 11 if on else ["block_map"])
    phases = [e[1] for e in log if e[0] == "phase"]
    assert phases == (["paged_idx_wired", "paged_kv_wired"] if on else ["paged_kv_wired"])
    if on:
        info = [e for e in log if e[0] == "phase" and e[1] == "paged_idx_wired"][0][2]
        assert info["s1_width"] == width and info["page_bytes"] == pi.page_bytes(11) and info["layers"] == 11


def test_wire_paged_refuses_a_layer_built_without_the_models_pidx(monkeypatch):
    M, m, log = _wire_rig(True, foreign_layer=7)
    monkeypatch.setattr(M, "BlockMapTable", lambda *a, **k: log.append("block_map"))
    with expect(ValueError, "built without the model's PagedIdx"):
        m._wire_paged()
    assert log == []  # nothing was allocated before the refusal
