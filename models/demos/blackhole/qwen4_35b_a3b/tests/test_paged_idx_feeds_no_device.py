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
    assert len(bm) == 1 and bm[0][1] == (0, 2, width) and bm[0][2] == dict(pd="pd", pairs=[0, 1], fold=False)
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


# ---- the wiring audit's A-1 (the K-split / dead-pool-lane stale-feed fallback) and A-6 (reset must zero the index pool) -----------------------------------------------------------------------------------
_FAST = dict(fused=True, idx_tail=True, idx_fast=True, kv_mode="row", seg_mask=True, mask_out=False)


def _shard(pidx, tables_created=True, **chain):
    sh = object.__new__(L.QsaShard)
    sh._tables_created, sh._fast_tables, sh._pidx_tables = tables_created, None, None
    sh.chain = SimpleNamespace(pidx=pidx, **chain)
    return sh


@pytest.mark.parametrize("why", ["ks_lanes_differ_from_the_live_lanes", "chain_configuration_not_analysed"])
def test_fallback_feed_keeps_the_paged_index_inputs(why, monkeypatch):
    """A-1 (BLOCKER for K-split / B = 4 serving): after the first feed, a chain whose ``LaneTables`` cannot be built (K-split geometry: ``ks.lanes != live lanes`` = a partly occupied pool; or a chain ``used_inputs`` does not analyse) fell back to the BARE
    ``si.host_lanes``: no ``it_tile`` / ``valid_rows`` / ``bound``, so ``_feed_devices`` left the three device tensors at the first feed's values for the rest of the run (stale pages written / read, no error).  The fallback now carries them, every round.
    """
    monkeypatch.delenv("QWEN4_FEED_FULL", raising=False)
    pool, rm, si = mk(4, 2, 2)
    chain = dict(_FAST, ks=SimpleNamespace(lanes=3)) if why.startswith("ks") else dict(_FAST, fused=False)
    sh = _shard(object(), **chain)
    ref = si.host_lanes([5, 6, 700, 701])
    for lp, vr in (
        ([5, 6, 700, 701], [1, 1, 175, 175]),
        ([9, 10, 702, 703], [2, 2, 175, 176]),
    ):  # the cached fallback, a second round with other positions: the rows follow the positions
        d = sh._lane_tables(si, None)(lp)
        assert set(d) == set(ref) | host_feed.PIDX_NAMES, why
        want = si.host_lanes(lp)
        for k in want:  # the reference tables are untouched
            assert torch.equal(d[k][0], want[k][0]), k
        assert d["valid_rows"][0].flatten()[:4].tolist() == vr
    flag_off = _shard(None, **chain)  # flag off: the bare reference call, byte-identical to before
    assert flag_off._lane_tables(si, None) == si.host_lanes


def test_fallback_feed_is_built_per_row_map(monkeypatch):
    """The paged-index tables of the fallback are cached per (cos table, row map): the two DP pairs of the mesh have their OWN row maps, so pair 1 must not be served pair 0's pages (a cache keyed on nothing would write / read the wrong pool pages)."""
    monkeypatch.delenv("QWEN4_FEED_FULL", raising=False)
    _, _, si0 = mk(4, 2, 2, seed=0)
    _, _, si1 = mk(4, 2, 2, seed=1)
    sh = _shard(object(), **dict(_FAST, ks=SimpleNamespace(lanes=3)))
    lp = [5, 6, 700, 701]
    t0 = sh._lane_tables(si0, None)(lp)["it_tile"][0]
    t1 = sh._lane_tables(si1, None)(lp)["it_tile"][0]
    assert torch.equal(t0, LaneTables(si0, host_feed.PIDX_NAMES)(lp)["it_tile"][0])
    assert torch.equal(t1, LaneTables(si1, host_feed.PIDX_NAMES)(lp)["it_tile"][0])
    assert not torch.equal(t0, t1)  # the two pairs really map other pages (else the test proves nothing)


def test_vectorised_feed_still_used_when_it_can_be_built(monkeypatch):
    """The fix touches the fallback only: a chain the vectorised builder covers still gets it, with the paged-index names."""
    monkeypatch.delenv("QWEN4_FEED_FULL", raising=False)
    pool, rm, si = mk(4, 2, 2)
    sh = _shard(object(), **_FAST)
    feed = sh._lane_tables(si, None)
    assert isinstance(feed, LaneTables) and host_feed.PIDX_NAMES <= feed.names


def test_forced_reference_feed_carries_the_paged_index_inputs(monkeypatch):
    """``QWEN4_FEED_FULL=1`` forces the reference tables for a chain that has a paged index too: the three names must still be fed."""
    monkeypatch.setenv("QWEN4_FEED_FULL", "1")
    pool, rm, si = mk(4, 2, 2)
    d = _shard(object(), **_FAST)._lane_tables(si, None)([5, 6, 700, 701])
    assert host_feed.PIDX_NAMES <= set(d)


class _FakePD:
    def __init__(self):
        self.fed, self.up = [], []

    def hosts(self, ts, dt, lay):
        return ("H", len(ts))

    def feed(self, h, t):
        self.fed.append(t)

    def upload(self, ts, dt, lay, mem):
        self.up.append(len(ts))
        return "T"


def test_feed_devices_refuses_a_feed_without_the_paged_index_inputs():
    """The loud guard: a chain with a paged index never accepts a per-step feed that lacks it_tile / valid_rows / bound (the device tensors would keep an earlier feed's values)."""
    h = {"cos": (torch.zeros(1), ttnn.bfloat16, ttnn.TILE_LAYOUT)}
    full = dict(h, **{n: (torch.zeros(1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT) for n in host_feed.PIDX_NAMES})
    sh = object.__new__(L.QsaShard)
    sh.chain = SimpleNamespace(pidx=object(), inp={}, ksplit_host=lambda x: x)
    pd = _FakePD()
    with expect(RuntimeError, r"lacks \['bound', 'it_tile', 'valid_rows'\]"):
        sh._feed_devices([h, h], pd)
    assert not pd.up and not pd.fed  # refused before anything was touched
    sh._feed_devices([full, full], pd)
    assert set(sh.chain.inp) == set(full)
    off = object.__new__(L.QsaShard)  # flag off: no guard (the reference tables are fed as before)
    off.chain = SimpleNamespace(pidx=None, inp={}, ksplit_host=lambda x: x)
    off._feed_devices([h, h], _FakePD())
    assert set(off.chain.inp) == {"cos"}


@pytest.mark.parametrize("mode", ["device", "host"])
def test_layer_reset_zeroes_the_index_pool_with_the_kv_and_the_ring(mode, monkeypatch):
    """A-6 / mutant M4: ``ConverterLayer.reset`` of a QSA layer must zero the index pool (``chain.idx``: the paged pool [pages, 1, 32, 128] or the static slab) along with the KV and the ring; the paged pool is only ever correct because the scorer masks
    columns past ``valid_rows`` and the writer fills a block before it becomes valid, so a reset that skipped it would hide dirt until the day one of those two facts changes.
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as MB
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import reset_fast

    t = {n: SimpleNamespace(name=n, shape=(762, 1, 32, 128), layout=ttnn.TILE_LAYOUT) for n in ("kv", "idx", "ring")}
    zeroed, copied = [], []
    monkeypatch.setattr(reset_fast, "device", lambda: mode == "device")
    monkeypatch.setattr(reset_fast, "zero_", lambda x: zeroed.append(x.name))
    monkeypatch.setattr(MB.ttnn, "from_torch", lambda z, dtype=None, layout=None: SimpleNamespace(z=z))
    monkeypatch.setattr(
        MB.ttnn,
        "copy_host_to_device_tensor",
        lambda z, x: copied.append((x.name, bool((z.z == 0).all()), tuple(z.z.shape))),
    )
    layer = object.__new__(MB.ConverterLayer)
    layer.kind, layer.mix = "qsa", SimpleNamespace(chain=SimpleNamespace(kv=t["kv"], idx=t["idx"], ring=t["ring"]))
    layer.reset()
    if mode == "device":
        assert sorted(zeroed) == ["idx", "kv", "ring"] and not copied
    else:
        assert (
            sorted(c[0] for c in copied) == ["idx", "kv", "ring"]
            and all(c[1] and c[2] == (762, 1, 32, 128) for c in copied)
            and not zeroed
        )
