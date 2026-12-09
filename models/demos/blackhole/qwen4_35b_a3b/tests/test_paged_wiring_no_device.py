# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, P1 audit D-456 items 4-5: the wiring rules of the paged KV enforced in code (options -> PagedKV, attach / freeze, the feed-thread epoch, refresh before every round, the adapter's reserve / release / liveness protocol
against the REAL host feeds) and the converted / refused unconverted sites (contract.py, the state byte model)."""

import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.tests.test_kv_rows_no_device import (
    KV,
    PARK,
    classify,
    rope,
    shape,
    split_rows,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv as pk
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import verdict_advance as va_mod
from models.demos.blackhole.qwen4_35b_a3b.ttnn.host_feed import SUPPORTED, LaneTables
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import contract as ct
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PoolFull, reserved_pages

sys.path.insert(0, str(Path(__file__).resolve().parent / "server"))
import fake_mtp as fk  # noqa: E402

fk.ensure_spec_decode()
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad  # noqa: E402

CTX = 4224  # = context 4096 + 128
RPU = 2


# ------------------------------------------------------------------------------------------------------------------------ options -> PagedKV
def opts(monkeypatch, on=True, **kw):
    monkeypatch.delenv(pk.MASK_ENV, raising=False)
    monkeypatch.delenv(
        va_mod.ENV, raising=False
    )  # the lever default (2) may have leaked in from a test that called apply_lever_defaults: paging refuses it
    monkeypatch.setenv(pk.ENV, "1" if on else "0")
    base = dict(live=8, context=16000, mtp_lanes=True, mesh_chips=(0, 1, 2, 3))
    return M.ModelOptions(**{**base, **kw})


def test_env_builds_one_pool_with_the_serving_geometry_and_default_is_static(monkeypatch):
    assert opts(monkeypatch, on=False).paged is None
    o = opts(monkeypatch)
    pg = o.paged
    assert (pg.h, pg.pool_users, pg.ctx, pg.pairs) == (
        4,
        8,
        16128,
        2,
    )  # B = 8: 4 users per pair, 8 pool lanes, context + 128
    assert pg.n_pages == reserved_pages(8) + 8 * (16128 // PAGE)  # the static slab's capacity + the reserved pages
    import dataclasses

    assert dataclasses.replace(o).paged is pg  # one object for every layer and chip of the build
    monkeypatch.setenv(pk.PAGES_ENV, "300")
    assert opts(monkeypatch).paged.n_pages == 300
    monkeypatch.setenv(pk.SHUFFLE_ENV, "7,8")
    pg = opts(monkeypatch).paged
    assert pg.pools[0].free != pg.pools[1].free  # a different permutation per pair
    monkeypatch.delenv(pk.SHUFFLE_ENV)
    pg = opts(monkeypatch).paged
    assert pg.pools[0].free == pg.pools[1].free  # unset: the same allocation order on both


@pytest.mark.parametrize("live_lanes", ["0", "1"])
@pytest.mark.parametrize("B", [4, 8, 16])
def test_pool_lanes_are_the_chains_pool_users_with_and_without_the_live_lanes_lever(monkeypatch, B, live_lanes):
    """K-split / ``QWEN4_QSA_LIVE_LANES=1`` shrinks the chain's pool to the live users of the pair: PagedKV must match it or ``QsaShard`` refuses the build (the window's B=4 arm)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_flag

    monkeypatch.delenv(qsa_flag.ENV_KSPLIT, raising=False)
    monkeypatch.setenv(qsa_flag.ENV_LIVE, live_lanes)
    o = opts(monkeypatch, live=B)
    h = o.paged.h
    assert o.paged.pool_users == L.QsaShard.chain_users(0, o.users // 4, None, h, qsa_flag.live_lanes_on())
    assert o.paged.pool_users == (h if live_lanes == "1" and h < o.users // 4 else o.users // 4)


@pytest.mark.parametrize(
    "kw, env, why",
    [
        (dict(mtp_lanes=False), {}, "MTP k=1 lanes"),
        (dict(mtp_k=2), {}, "MTP k=1 lanes"),
        (dict(mesh_chips=None), {}, "spans both QSA pairs"),
        (dict(mesh_chips=(0, 1)), {}, "spans both QSA pairs"),
        (dict(), {pk.MASK_ENV: "0"}, "owner-flag blend"),
        (
            dict(),
            {va_mod.ENV: "2"},
            "VERDICT_ADVANCE=0 or 1",
        ),  # audit R2 C3: option time, not the first round after the boot
    ],
)
def test_options_refuse_what_paging_does_not_cover(monkeypatch, expect_error, kw, env, why):
    monkeypatch.delenv(va_mod.ENV, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv(pk.ENV, "1")
    base = dict(live=8, context=16000, mtp_lanes=True, mesh_chips=(0, 1, 2, 3))
    with expect_error(ValueError, why):
        M.ModelOptions(**{**base, **kw})


def test_verdict_advance_level_2_is_fine_when_paging_is_off(monkeypatch):
    """The C3 refusal is paging's: the static slab keeps the shipped lever default (level 2) working."""
    monkeypatch.delenv(pk.MASK_ENV, raising=False)
    monkeypatch.setenv(pk.ENV, "0")
    monkeypatch.setenv(va_mod.ENV, "2")
    assert M.ModelOptions(live=8, context=16000, mtp_lanes=True, mesh_chips=(0, 1, 2, 3)).paged is None


def test_an_explicit_paged_pool_with_verdict_advance_level_2_is_refused_at_option_time(monkeypatch, expect_error):
    """Audit R2 C3, the other entry: ``ModelOptions(paged=<PagedKV>)`` (a caller that builds the pool itself) skips ``from_options``; level 2 (the lever default) must still be refused when the options are built."""
    monkeypatch.setenv(pk.ENV, "0")
    monkeypatch.setenv(va_mod.ENV, "2")
    with expect_error(ValueError, "VERDICT_ADVANCE=0 or 1"):
        M.ModelOptions(live=8, context=16000, mtp_lanes=True, mesh_chips=(0, 1, 2, 3), paged=pk.PagedKV(4, 8, 16128))
    monkeypatch.setenv(va_mod.ENV, "1")
    assert (
        M.ModelOptions(
            live=8, context=16000, mtp_lanes=True, mesh_chips=(0, 1, 2, 3), paged=pk.PagedKV(4, 8, 16128)
        ).paged
        is not None
    )


def test_verdict_advance_levels_0_and_1_build_a_paged_pool(monkeypatch):
    monkeypatch.delenv(pk.MASK_ENV, raising=False)
    monkeypatch.setenv(pk.ENV, "1")
    for level in ("0", "1"):
        monkeypatch.setenv(va_mod.ENV, level)
        assert M.ModelOptions(live=8, context=16000, mtp_lanes=True, mesh_chips=(0, 1, 2, 3)).paged is not None


def mixer_view(rowmaps, mask):
    """``LayerPF.mixer`` of an attention layer with every device call stubbed: records the row map the forward ran with."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import sp4_dev

    seen = []

    class QP:
        def __init__(self):
            self.rowmaps, self.rm, self.write_mask = rowmaps, None, None

        def _pad_rows(self, t):
            return 128

        def forward(self, x, qslot, pos0, t, **kw):
            seen.append((self.rm, self.write_mask))
            return x

    lp = object.__new__(sp4_dev.LayerPF)
    lp.kind, lp.qp = "qsa", QP()
    lp._pair_rows = lambda pair: (mask, None)
    return lp, seen


def test_mixer_runs_each_request_through_its_owner_pairs_row_map(monkeypatch):
    pg = pk.PagedKV(h=2, pool_users=4, ctx=CTX, shuffle_seeds=(11, 12))
    lp, seen = mixer_view(pg.rowmaps, "mask")
    x = NS(shape=(1, 1, 128, 8))
    for pair in (0, 1, 1, 0):
        lp.mixer(x, NS(binding=NS(dp_pair=pair, qslot=0), pos0=0, n_real=128, vision=None), None)
    assert [rm is pg.rowmaps[pair] for (rm, _), pair in zip(seen, (0, 1, 1, 0))] == [True] * 4
    assert (
        pg.rowmaps[0] is not pg.rowmaps[1] and lp.qp.rm is None and lp.qp.write_mask is None
    )  # reset after every request


def test_mixer_refuses_a_paged_pool_without_the_owner_flag_blend(expect_error):
    pg = pk.PagedKV(h=2, pool_users=4, ctx=CTX)
    lp, seen = mixer_view(pg.rowmaps, None)
    with expect_error(ValueError, "owner-flag blend"):
        lp.mixer(NS(shape=(1, 1, 128, 8)), NS(binding=NS(dp_pair=0, qslot=0), pos0=0, n_real=128, vision=None), None)
    assert not seen and lp.qp.rm is None  # nothing ran


def lane_shard(pg, fast, monkeypatch):
    """``QsaShard._lane_hosts`` of a 1x4-mesh chain (canonical rows, row0 = 0) without a device: the feed half only."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import host_feed
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L

    sh = object.__new__(L.QsaShard)
    sh.paged, sh.rpu, sh.live, sh.row0 = pg, RPU, pg.h, 0
    sh.block = pg.pool_users * RPU
    sh.shape = shape(pg.pool_users, ctx=pg.ctx, rowmap=pg.rowmaps[0])
    sh.chain, sh._tables_created, sh._fast_tables = NS(ks=None), fast, None
    monkeypatch.setattr(host_feed, "used_inputs", lambda chain: SUPPORTED)
    return sh


@pytest.mark.parametrize("fast", [False, True])
def test_lane_hosts_build_each_pairs_feeds_from_its_own_row_map(monkeypatch, fast):
    """The audit's 2c at the level the mesh feeds use (``QsaShard._lane_hosts``, reference ``host_lanes`` and the vectorised ``LaneTables`` cache): a different shuffle per pair, so a pair fed from pair 0's map writes
    and reads other pages than its own."""
    pg = pk.PagedKV(h=4, pool_users=4, ctx=CTX, shuffle_seeds=(21, 22))
    for lane in range(8):
        pg.reserve(lane, 1500)
    pg.set_live(np.ones(8, dtype=bool))
    sh = lane_shard(pg, fast, monkeypatch)
    cos, sin = rope(pg.ctx)
    pos = [300 + 40 * u for u in range(4)]
    lp = [pos[u] + r for u in range(4) for r in range(RPU)]
    hosts = sh._lane_hosts(lp * 2, cos, sin, [0, 0, 1, 1])
    assert (
        hosts[0] is hosts[1] and hosts[2] is hosts[3] and hosts[0] is not hosts[2]
    )  # devices of one pair share the dict
    for pair in (0, 1):
        rm = pg.rowmaps[pair]
        rows = split_rows(hosts[2 * pair]["mt_row"])[: 4 * RPU]
        kind, lane, off = classify(rm, rows, pg.ctx)
        assert (kind == KV).all() and (lane == np.repeat(np.arange(4), RPU)).all() and (off == np.array(lp)).all(), pair
        other = rm.rows(np.repeat(np.arange(4), RPU), np.array(lp))
        assert np.array_equal(rows, other)  # exactly this pair's table
    assert not np.array_equal(
        split_rows(hosts[0]["mt_row"])[:8], split_rows(hosts[2]["mt_row"])[:8]
    )  # the pairs hold different pages


# ------------------------------------------------------------------------------------------------------------------------ attach / freeze
def test_chain_paged_is_attached_before_freeze_and_immutable_after(expect_error):
    pg = pk.PagedKV(h=2, pool_users=4, ctx=CTX)
    c = NS(paged=None, froze=False, freeze_paged=lambda: None)
    with expect_error(RuntimeError, "block table must be allocated"):
        pg.attach(c)  # no table yet: a chain attached before the table exists would be captured without the remap
    with expect_error(RuntimeError, "freeze needs"):
        pg.freeze()
    pg.table = tbl = NS(refresh=lambda: False)
    chains = [NS(paged=None, n=0) for _ in range(3)]
    for ch in chains:
        ch.freeze_paged = lambda ch=ch: setattr(ch, "n", ch.n + 1)
        pg.attach(ch)
    pg.chains[1].paged = None  # a chain that lost its table
    with expect_error(RuntimeError, "freeze needs"):
        pg.freeze()
    pg.chains[1].paged = tbl
    pg.freeze()
    pg.freeze()  # idempotent
    assert [ch.n for ch in chains] == [1, 1, 1]
    with expect_error(RuntimeError, "fixed after"):
        pg.attach(NS(paged=None))
    stock = object.__new__(qs.QsaChipStock)
    stock.paged = tbl
    stock.freeze_paged()
    with expect_error(RuntimeError, "fixed after"):
        stock.paged = None
    assert stock.paged is tbl


def test_a_paged_pool_without_a_block_table_raises_at_the_remap(expect_error):
    pg = pk.PagedKV(h=2, pool_users=4, ctx=CTX)
    stock = object.__new__(qs.QsaChipStock)
    stock.s = NS(rm=pg.rowmaps[0])
    with expect_error(RuntimeError, "no block table"):
        stock._remap_ids()
    stock.s = NS(rm=NS(paged=False))
    stock._remap_ids()  # the static slab: no remap, no error


def test_reserve_makes_a_lane_live_until_the_caller_takes_over_liveness():
    pg = pk.PagedKV(h=2, pool_users=4, ctx=CTX)
    v0 = pg.version
    pg.reserve(0, 300)
    assert pg.version == v0 + 1  # the device block maps are stale until they see the new version
    assert pg.live[0, 0] and pg.rowmaps[0].active(np.arange(4)).tolist() == [
        True,
        False,
        False,
        False,
    ]  # harness: reserved = live
    e = pg.epoch
    pg.set_live(np.array([False, False, False, False]))  # the adapter: its liveness from now on
    assert pg.manual and not pg.rowmaps[0].active(np.arange(4)).any() and pg.epoch > e
    pg.reserve(1, 300)
    assert not pg.live[0, 1]  # reserved, prefilled, not decoding yet
    pg.set_live(np.array([False, True, False, False]))
    assert pg.rowmaps[0].active(np.arange(4)).tolist() == [False, True, False, False]
    e, v = pg.epoch, pg.version
    assert not pg.release(3) and (pg.epoch, pg.version) == (e, v)  # releasing nothing changes nothing (no table upload)
    assert pg.release(1) and pg.version > v and pg.epoch > e and not pg.live[0, 1]


def test_feed_thread_tables_of_an_older_epoch_are_dropped_and_the_table_refreshed_every_round():
    from concurrent.futures import Future

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import FeedPrefetch, MtpV2Model

    pg = pk.PagedKV(h=2, pool_users=4, ctx=CTX)
    refreshed = []
    pg.table = NS(refresh=lambda: refreshed.append(1))
    chain = NS(paged=pg.table, freeze_paged=lambda: None)
    pg.chains.append(chain)
    m = object.__new__(MtpV2Model)
    m.paged = pg
    fut = Future()
    fut.set_result("hosts")
    pre = FeedPrefetch(key=(), epoch=pg.snapshot(), lanes=fut)
    assert (
        m._paged_round_start(pre).lanes is fut and pg.frozen and refreshed == [1]
    )  # same epoch: the worker's tables are used
    pg.reserve(0, 200)  # a request joined while the worker was building
    pre2 = FeedPrefetch(key=(), epoch=0, lanes=fut)
    assert m._paged_round_start(pre2).lanes is None and refreshed == [1, 1]  # stale: rebuilt inline by the caller
    assert m._paged_round_start(None) is None and len(refreshed) == 3
    pg.set_live(np.zeros(4, dtype=bool))
    stale = FeedPrefetch(key=(), epoch=pg.snapshot() - 1, lanes=fut)
    assert m._paged_round_start(stale).lanes is None  # a liveness change alone also invalidates


def test_a_paged_round_starts_with_the_paged_round_start_before_any_feed(expect_error):
    """P1 audit R2 C1: ``round()`` must call ``_paged_round_start`` (freeze, table refresh, stale feed tables) right after the prefetch is taken and before anything is built; a paging-off round must not."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import MtpV2Model

    class Stop(Exception):
        pass

    def model(paged):
        m, seen = object.__new__(MtpV2Model), []
        m.paged, m._pending, m.opts, m.B = paged, False, NS(users=16, context=16000), 8
        m._take_prefetch = lambda x, d, pos: seen.append("take") or "pre"

        def start(pre):
            seen.append(("start", pre))
            raise Stop

        m._paged_round_start = start
        return m, seen

    x, d, pos = torch.zeros(8, dtype=torch.long), torch.zeros(8, dtype=torch.long), np.zeros(8, dtype=np.int64)
    m, seen = model(object())
    with expect_error(Stop):
        m.round(x, d, pos)
    assert seen == ["take", ("start", "pre")]  # the prefetch the start hook gets is the one that was taken
    m, seen = model(
        None
    )  # static: the hook is never called (the round runs on into the unbuilt fake and fails somewhere unrelated)
    try:
        m.round(x, d, pos)
    except Stop:
        raise AssertionError("a paging-off round called the paged round start")
    except Exception:  # noqa: BLE001 - incidental: the fake model has nothing the rest of the round needs
        pass
    assert seen == ["take"]


# ------------------------------------------------------------------------------------------------------------------------ the adapter against the real feeds
H, POOL_USERS = 4, 8  # B = 8: pair_users 4, pool lanes users // 4 = 8


class PagedFakeMtp(fk.FakeMtp):
    """The toy model + what the paged decode does with the pages: every round builds the REAL lane tables of both pairs (``LaneTables`` on the pair's row map and liveness) and 'writes' the KV rows
    ``mt_row`` into a per-pair pool, tagged by the lane; a round fails if an idle lane writes anywhere but the park page or a live lane anywhere but its own pages.
    """

    def __init__(self, B, context, paged):
        super().__init__(B, context)
        self.paged = paged
        self.kv = [np.zeros(paged.n_pages * PAGE, dtype=np.int64) for _ in range(2)]  # 0 = never written
        self.cos, self.sin = rope(paged.ctx)
        self.tables_built = 0

    def round(self, x, d, pos):
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import lane_positions

        pg, B = self.paged, self.B
        pg.freeze() if pg.table is not None else None
        lp = lane_positions(pos, B, pg.h)
        for p in (0, 1):
            rm = pg.rowmaps[p]
            si = qs.StepInputs(shape(pg.pool_users, ctx=pg.ctx, rowmap=rm), 0, self.cos, self.sin, pg.h, RPU)
            host = LaneTables(si, SUPPORTED)(
                lp[16 * p : 16 * p + pg.h * RPU]
            )  # ValueError / AssertionError here = the first-round crash of the audit
            self.tables_built += 1
            rows = split_rows(host["mt_row"])[: pg.h * RPU]
            kind, lane, off = classify(rm, rows, pg.ctx)
            for k in range(pg.h * RPU):
                u = k // RPU
                if pg.live[p, u]:
                    assert (
                        kind[k] == KV and lane[k] == u
                    ), f"pair {p} live user {u} row {k} wrote kind {kind[k]} lane {lane[k]}"
                else:
                    assert (
                        kind[k] == PARK
                    ), f"pair {p} idle user {u} (mapped {rm.pool.mapped[u]}) writes kind {kind[k]} lane {lane[k]}: it must park"
                self.kv[p][rows[k]] = 1 + 1000 * (u + 1) + off[k]
        return super().round(x, d, pos)


class PagedFakeDriver(fk.FakeDriver):
    """Prefill writes the prompt rows through the pair's row map (strict ``rows``: a lane without pages raises) and tags them as that lane's prefill."""

    def prefill_forward(self, ids, tag, user=None):
        pg, model = self.model.paged, self.model
        pair, u = pg.where(user)
        rows = pg.rowmaps[pair].rows(
            u, np.arange(len(ids))
        )  # the adapter must have reserved the lane's pages before the driver runs
        model.kv[pair][rows] = -(1 + u)  # prefill tag of lane u
        return super().prefill_forward(ids, tag, user=user)


def make_paged(B=8, pages=None, context=CTX - 128):
    pg = pk.PagedKV(h=H, pool_users=POOL_USERS, ctx=context + 128, pages_per_pair=pages, shuffle_seeds=(5, 6))
    model = PagedFakeMtp(B, context, pg)
    a = ad.Qwen4MTPForCausalLM(model, PagedFakeDriver(model), None, B, context, mrope=True, ms_cls=None)
    return a, model, pg


def prompt(seed, n):
    import random

    r = random.Random(seed)
    return [r.randrange(1, fk.VOCAB) for _ in range(n)]


def test_warmup_rounds_with_every_lane_idle_do_not_crash_and_write_only_the_park_page():
    a, model, pg = make_paged()
    a._warmed_prefill = True
    a.warmup_model_decode(enable_trace=True)  # TRACE_WARMUP_ROUNDS idle rounds: no page mapped anywhere
    assert model.tables_built == 2 * ad.TRACE_WARMUP_ROUNDS and not pg.live.any()
    assert all(not (kv[PAGE:] != 0).any() for kv in model.kv)  # nothing outside the scratch page was written


def test_a_reserved_lane_that_is_not_decoding_yet_keeps_its_pages_intact_for_many_idle_rounds():
    a, model, pg = make_paged()
    sim = fk.PluginSim(a)
    sim.prefill(prompt(1, 40), 400)  # slot 0 decodes
    toks = torch.tensor([prompt(2, 300)], dtype=torch.int64)
    a.prefill_forward(
        toks, None, None, prompt_lens=np.array([300]), start_pos=np.array([0]), empty_slots=[1]
    )  # slot 1: prefilled, but the plugin does not decode it yet
    pair, u = pg.where(a.lanes.lane[1])
    rows = pg.rowmaps[pair].rows(u, np.arange(300))
    before = model.kv[pair][rows].copy()
    for _ in range(6):  # the other request decodes N rounds while lane 1 idles at PARK_POS
        sim.step()
    assert np.array_equal(model.kv[pair][rows], before) and (before == -(1 + u)).all()
    assert not pg.live[pair, u] and pg.pools[pair].mapped[u] > 0  # reserved, not live


def test_requests_join_and_finish_pages_recycle_and_every_round_obeys_the_feed_rules():
    a, model, pg = make_paged()
    import random

    rng, sim, pending = random.Random(3), fk.PluginSim(a), []
    free0 = [len(p.free) for p in pg.pools]
    jobs = [(prompt(100 + i, rng.randrange(5, 90)), rng.randrange(8, 60)) for i in range(20)]
    while jobs or sim.reqs:
        while jobs and len(sim.reqs) < 8 and rng.random() < 0.5:
            p, n = jobs.pop()
            pending.append((sim.prefill(p, n), p))
        if sim.reqs:
            sim.step(shuffle=(lambda rs: rng.sample(rs, len(rs))) if rng.random() < 0.4 else None)
    for r, p in pending:
        assert r.out == fk.chain(p, r.max_new)  # the toy streams are right through the paged wiring
    assert [len(p.free) for p in pg.pools] == free0 and not any(any(p.mapped) for p in pg.pools)  # every page came back
    assert not pg.live.any() and model.tables_built > 20


def test_pool_exhaustion_is_a_request_error_and_leaves_no_half_state(expect_error):
    need = -(-(CTX - 128 + 2) // PAGE)  # pages of one full-context lane
    a, model, pg = make_paged(pages=reserved_pages(POOL_USERS) + need)  # room for ONE lane per pair
    sim = fk.PluginSim(a)
    sim.prefill(prompt(1, 20), 4)  # slot 0 = lane 0 = pair 0
    toks = torch.tensor([prompt(2, 20)], dtype=torch.int64)
    free = [len(p.free) for p in pg.pools]
    with expect_error(ad.Qwen4RequestError, "no KV pages"):
        a.prefill_forward(
            toks, None, None, prompt_lens=np.array([20]), start_pos=np.array([0]), empty_slots=[1]
        )  # lane 1 is pair 0 too: the pair is full
    assert [len(p.free) for p in pg.pools] == free and not a._tags.get(a.lanes.lane[1])
    a.prefill_forward(
        toks, None, None, prompt_lens=np.array([20]), start_pos=np.array([0]), empty_slots=[H]
    )  # lane 4 = pair 1: its own pool has room


def test_a_failed_prefill_returns_its_pages(expect_error):
    a, model, pg = make_paged()

    def boom(ids, tag, user=None):
        raise RuntimeError("device error")

    a.driver.prefill_forward = boom
    free = [len(p.free) for p in pg.pools]
    toks = torch.tensor([prompt(2, 20)], dtype=torch.int64)
    with expect_error(RuntimeError, "device error"):
        a.prefill_forward(toks, None, None, prompt_lens=np.array([20]), start_pos=np.array([0]), empty_slots=[0])
    assert [len(p.free) for p in pg.pools] == free


def test_a_paged_round_must_say_which_lanes_are_live(expect_error):
    a, model, pg = make_paged()
    with expect_error(ValueError, "which lanes are live"):
        a._round(np.zeros(8), np.zeros(8), np.zeros(8, dtype=np.int64))


def test_the_driver_slot_table_must_match_the_page_tables(expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import entry

    model = NS(paged=NS(h=3), opts=NS(live=8, users=32), feed_prompts=None)  # a V2 model: lanes = B
    with expect_error(ValueError, "SlotTable has 4"):
        entry.attach(model, None, NS(topology=None), (0, 1, 2, 3), {}, None)


# ------------------------------------------------------------------------------------------------------------------------ the prefill driver owns the pages of its lanes (every caller, not only the server adapter)
@pytest.fixture(scope="module")
def layer_types():
    from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config
    from models.demos.blackhole.qwen4_35b_a3b.tests.test_prefill_driver_no_device import SNAPSHOT

    return Qwen4Config.from_json(SNAPSHOT / "config.json").layer_types


def paged_driver(layer_types, pg, **be_kw):
    from models.demos.blackhole.qwen4_35b_a3b.tests.test_prefill_driver_no_device import FakeBackend
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver as d

    be = FakeBackend(layer_types, **be_kw)
    return d.PrefillDriver(be, d.SlotTable(8, CTX - 128, 2), layer_types=layer_types, chunk=1024, pages=pg), be


def test_driver_reserves_before_the_first_chunk_and_releases_with_the_lane(layer_types):
    pg = pk.PagedKV(h=4, pool_users=4, ctx=CTX)
    drv, be = paged_driver(layer_types, pg)
    assert not any(p.mapped[0] for p in pg.pools)
    seen = []
    orig = be.begin
    be.begin = lambda b: (seen.append(list(pg.pools[1].mapped)), orig(b))[
        1
    ]  # the backend's begin sees the pages already mapped
    drv.prefill_forward(list(range(1, 301)), "a", user=5)  # lane 5 = pair 1 user 1
    assert (
        seen == [[0, (CTX - 128) // PAGE + 1, 0, 0]] and pg.live[1, 1]
    )  # the whole slot (+ the 2 spare rows), harness liveness
    drv.release("a")
    assert not any(any(p.mapped) for p in pg.pools) and not pg.live.any()


def test_driver_failure_and_pool_exhaustion_leave_no_pages_and_no_bound_lane(layer_types, expect_error):
    pg = pk.PagedKV(h=4, pool_users=4, ctx=CTX)
    drv, be = paged_driver(layer_types, pg, fail_at=1)
    with expect_error(RuntimeError, "boom"):
        drv.prefill_forward(list(range(1, 3000)), "a", user=0)
    assert not any(any(p.mapped) for p in pg.pools) and drv.slots.bound == {}
    tiny = pk.PagedKV(h=4, pool_users=4, ctx=CTX, pages_per_pair=reserved_pages(4) + 1)
    drv, be = paged_driver(layer_types, tiny)
    with expect_error(PoolFull, "pages"):
        drv.prefill_forward(list(range(1, 100)), "b", user=0)
    assert drv.slots.bound == {} and not be.ev  # the slot was released and the device never saw the request


# ------------------------------------------------------------------------------------------------------------------------ unconverted sites
def paged_snapshot_model(
    pg, W=512
):  # a real plain pool row width (``ksplit.strip_ones`` refuses unknown widths); values stay < 2^24: exact in float32
    pool = [torch.arange(pg.n_pages * PAGE * W, dtype=torch.float32).reshape(1, 1, -1, W) * (p + 1) for p in range(2)]
    chain = NS(kv="kv", idx="idx", ring="ring")
    read = lambda name, d: {  # noqa: E731
        "kv": pool[d // 2],
        "idx": torch.zeros(pg.pool_users, 1, 64, 4),
        "ring": torch.zeros(1, pg.pool_users, 32, 4),
    }[name]
    model = NS(layer_ids=[3], layers=[NS(kind="qsa", mix=NS(chain=chain, paged=pg))], parts=NS(), pos=0)
    return model, read, pool


def test_contract_snapshot_reads_the_lanes_rows_through_the_owner_pairs_page_table():
    pg = pk.PagedKV(h=2, pool_users=4, ctx=CTX, shuffle_seeds=(11, 12))
    for lane in range(4):
        pg.reserve(lane, 1000)
    model, read, pool = paged_snapshot_model(pg)
    assert ct.qsa_pool_users(model, read) == 4  # not the kv pool's dim 1 (= 1)
    n = 700
    for lane in (1, 3):  # pair 0 user 1, pair 1 user 1
        snap = ct.snapshot(model, lane, n, read, devices=4, qusers=2, v2=True, pool_users=4)
        pair, user = divmod(lane, 2)
        rows = pg.rowmaps[pair].rows(user, np.arange(n))
        for d in (2 * pair, 2 * pair + 1):
            assert torch.equal(snap[f"qsa_kv_rows[3]@{d}"], pool[pair].reshape(-1, 512)[torch.from_numpy(rows)])
        assert not any(
            k.endswith(f"@{d}") and "qsa_kv" in k for d in (2 * (1 - pair), 2 * (1 - pair) + 1) for k in snap
        )
    assert not np.array_equal(
        pg.rowmaps[0].rows(1, np.arange(n)), pg.rowmaps[1].rows(1, np.arange(n))
    )  # the pairs hold different pages


def test_nonowner_scan_of_a_paged_pool_is_refused(expect_error):
    pg = pk.PagedKV(h=2, pool_users=4, ctx=CTX)
    model, read, _ = paged_snapshot_model(pg)
    with expect_error(NotImplementedError, "page canary"):
        ct.nonowner_max_abs(model, 1, read, qusers=2, pool_users=4)


def test_state_byte_model_of_the_paged_pool():
    from models.demos.blackhole.qwen4_35b_a3b.tests.test_model_no_device import CFG
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.state import StateSpec

    static = StateSpec.from_config(CFG, users=32, context=8192)
    q = static.qsa_users
    pages = reserved_pages(q) + q * (static.ctx // PAGE)
    paged = StateSpec.from_config(CFG, users=32, context=8192, kv_pool_pages=pages)
    row = static.qsa[0].shape[-1]
    assert paged.qsa[0].shape == (1, 1, pages * PAGE, row)
    assert (
        paged.qsa[0].bytes - static.qsa[0].bytes == reserved_pages(q) * PAGE * row * 2
    )  # the reserved pages and nothing else
    assert paged.qsa[1:] == static.qsa[1:]  # the index cache / ring / staging stay per-lane slabs
    assert paged.block_table[0].shape == (1, 1, 32, static.qsa[1].shape[2]) and static.block_table == ()
    assert (
        paged.total_bytes - static.total_bytes
        == paged.qsa_layers * (paged.qsa[0].bytes - static.qsa[0].bytes) + paged.block_table[0].bytes
    )


def test_driver_on_reserve_runs_after_the_reserve_and_before_begin_with_the_fresh_range(layer_types):
    """A12 hook point: every page of the lane is mapped, nothing ran on the lane yet; ``fresh`` = ``PagedKV.take_fresh`` (the new logical pages), None without a paged pool."""
    pg = pk.PagedKV(h=4, pool_users=4, ctx=CTX)
    drv, be = paged_driver(layer_types, pg)
    seen = []
    orig = be.begin
    be.begin = lambda b: (seen.append(("begin", list(pg.pools[1].mapped))), orig(b))[1]
    drv.prefill_forward(
        list(range(1, 301)),
        "a",
        user=5,
        on_reserve=lambda b, f: seen.append(("zero", b.user, f, list(pg.pools[1].mapped))),
    )
    pages = (CTX - 128) // PAGE + 1
    assert seen[0] == ("zero", 5, (0, pages), [0, pages, 0, 0]) and seen[1][0] == "begin"
    assert pg.take_fresh(5) is None  # the driver drained it: the hook is told once
    drv.release("a")
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver as d

    static = d.PrefillDriver(be, d.SlotTable(8, CTX - 128, 2), layer_types=layer_types, chunk=1024, pages=None)
    got = []
    static.prefill_forward(list(range(1, 100)), "s", user=0, on_reserve=lambda b, f: got.append(f))
    assert got == [None]


def test_driver_on_reserve_raising_gives_the_slot_back_and_runs_nothing_on_the_lane(layer_types, expect_error):
    pg = pk.PagedKV(h=4, pool_users=4, ctx=CTX)
    drv, be = paged_driver(layer_types, pg)

    def boom(b, f):
        raise RuntimeError("zero failed")

    with expect_error(RuntimeError, "zero failed"):
        drv.prefill_forward(list(range(1, 300)), "a", user=0, on_reserve=boom)
    assert drv.slots.bound == {} and not be.ev  # the slot is free again and the device never saw the request
    drv.prefill_forward(
        list(range(1, 300)), "b", user=0
    )  # the lane is usable (its pages stay mapped: the adapter releases them, as for any failed prefill)
