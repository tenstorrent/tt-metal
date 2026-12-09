# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device (A12 admission hook, agent A; b5's ``p3/P3_DRAFT_ZERO_SPEC_v1.md``): WHICH pages the device-side draft zero is told about, and WHEN.

``PagedKV.take_fresh(lane)`` = the logical pages ``[lo, hi)`` a request newly took from the free list (cold, grow, hit; never a shared prefix page), the driver's ``on_reserve(binding, fresh)`` runs after every page is mapped and before
``backend.begin`` / any chunk, and the adapter passes ``model.zero_draft_pages(lane, lo, hi)`` there only under ``QWEN4_A12_DRAFT_ZERO=1`` (a model without it refuses the flag at construction).  Flag off: nothing is passed.
What they cannot prove: the zero itself (b5's device code: the spec's L1-L4 tests), that it completes before the lane's first decode round (same command queue, silicon), or acceptance with / without it (an open measurement).
"""

import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_adapter_prefix_host as t  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv as pk  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PairPool, PoolFull  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.shared_pool import SharedPairPool  # noqa: E402

CTX = 4224


def mk(cls=SharedPairPool, **kw):
    return pk.PagedKV(h=2, pool_users=4, ctx=CTX, pool_cls=cls, shuffle_seeds=(7, 8), **kw)


def pages_of(pg, lane, lo, hi):
    pair, user = pg.where(lane)
    return pg.pools[pair].table[user, lo:hi].tolist()


# ---------------------------------------------------------------------------------------------------------------- the range
@pytest.mark.parametrize("cls", [PairPool, SharedPairPool])
def test_a_cold_reserve_is_one_range_from_page_0_and_is_forgotten_once_taken(cls):
    pg = mk(cls)
    new = pg.reserve(1, 1000)
    lo, hi = pg.take_fresh(1)
    assert (lo, hi) == (0, len(new)) and pages_of(
        pg, 1, lo, hi
    ) == new  # the range IS what reserve returned, in logical order
    assert pg.take_fresh(1) is None and pg.take_fresh(0) is None  # drained; another lane never had one


@pytest.mark.parametrize("cls", [PairPool, SharedPairPool])
def test_a_grow_gives_only_the_added_pages_and_an_undrained_range_merges(cls):
    pg = mk(cls)
    a = pg.reserve(0, 300)
    assert pg.take_fresh(0) == (0, len(a))
    b = pg.reserve(0, 1500)
    assert pg.take_fresh(0) == (len(a), len(a) + len(b)) and pages_of(pg, 0, len(a), len(a) + len(b)) == b
    c = pg.reserve(2, 300)
    d = pg.reserve(2, 1500)  # no drain between the two reserves: one merged range
    assert pg.take_fresh(2) == (0, len(c) + len(d))
    assert pg.reserve(2, 1500) == [] and pg.take_fresh(2) is None  # an idempotent re-reserve adds nothing


def test_a_hit_range_starts_after_the_shared_pages_and_a_fully_shared_hit_has_none():
    pg = mk()
    pool = pg.pools[0]
    pg.reserve(0, 1500)
    pg.take_fresh(0)
    shared = pages_of(pg, 0, 0, 3)
    for p in shared:
        pool.hold(p)
    pg.release(0)
    new = pg.reserve_shared(1, shared, 1500)
    lo, hi = pg.take_fresh(1)
    assert lo == 3 and pages_of(pg, 1, 0, 3) == shared and pages_of(pg, 1, lo, hi) == new
    assert not set(new) & set(shared)  # a shared page is never in the range: the zero never touches it
    pg.release(1)
    assert (
        pg.reserve_shared(1, shared, 3 * PAGE - pk.EXTRA) == [] and pg.take_fresh(1) is None
    )  # nothing new: only the draft page is zeroed
    pool.check()


@pytest.mark.parametrize("cls", [PairPool, SharedPairPool])
def test_release_forgets_an_undrained_range_and_a_failed_reserve_records_nothing(cls):
    pg = mk(cls)
    pg.reserve(0, 1000)
    pg.release(0)
    assert pg.take_fresh(0) is None
    tiny = pk.PagedKV(h=2, pool_users=4, ctx=CTX, pool_cls=cls, pages_per_pair=pk.reserved_pages(4) + 1)
    with pytest.raises(PoolFull):  # allow-pytest.raises: no repo-level fixture under --confcutdir
        tiny.reserve(0, 1000)
    assert tiny.take_fresh(0) is None


def test_every_non_shared_page_of_a_lane_is_zeroed_at_its_admission_whatever_the_history():
    """Property: simulate the zero (a page is clean only after ``take_fresh`` handed it out; a freed or evicted page is dirty again).  At the end of every admission every page of the lane that is not a shared
    prefix page is clean, over random cold / hit / release / hold / drop sequences (eviction included: a reclaimed cached page comes back through ``reserve`` as a fresh one).
    """
    rnd = random.Random(2)
    for seed in range(6):
        pg = pk.PagedKV(
            h=2,
            pool_users=4,
            ctx=CTX,
            pool_cls=SharedPairPool,
            shuffle_seeds=(seed, seed + 1),
            pages_per_pair=pk.reserved_pages(4) + 60,
        )
        pool = pg.pools[0]
        clean = np.zeros(pool.n_pages, dtype=bool)
        held = []
        for _ in range(250):
            lane = rnd.choice([0, 1])  # pair 0
            op = rnd.choice(["cold", "hit", "release", "hold", "drop"])
            try:
                if op == "release":
                    pg.release(lane)
                    continue
                if op == "hold" and pool.mapped[lane]:
                    p = int(pool.table[lane, rnd.randrange(pool.mapped[lane])])
                    if p >= pool.reserved and not pool.held[p]:
                        pool.hold(p)
                        held.append(p)
                    continue
                if op == "drop" and held:
                    pool.drop(held.pop(rnd.randrange(len(held))))
                    continue
                if op == "cold":
                    pg.release(lane)
                    pg.reserve(lane, rnd.choice([200, 700, 1500, 2600]))
                    shared = []
                else:  # hit on up to 2 held pages that no lane maps (the harness, not the cache: any held data page is a legal ``shared``)
                    cand = [p for p in held if pool.held[p]]
                    shared = cand[: rnd.choice([1, 2])] if cand else []
                    if not shared:
                        continue
                    pg.release(lane)
                    pg.reserve_shared(lane, shared, rnd.choice([700, 1500, 2600]))
            except (PoolFull, ValueError):
                pg.take_fresh(lane)
                continue
            rng = pg.take_fresh(lane)
            if rng is not None:
                clean[pages_of(pg, lane, *rng)] = True
            mine = pool.table[lane, : pool.mapped[lane]].tolist()
            assert all(clean[p] or p in shared for p in mine), (seed, op, mine, shared)
            # a page that left every lane and the index is free again: dirty
            if pool.free:
                clean[np.array(pool.free, dtype=np.int64)] = False
            pool.check()


# ---------------------------------------------------------------------------------------------------------------- the driver and the adapter
def test_the_adapter_passes_the_hook_only_under_the_flag_and_only_to_a_model_that_has_it(monkeypatch, expect_error):
    monkeypatch.delenv(ad.A12_ENV, raising=False)
    a, model, drv, pg = t.make()
    assert a._a12 is None
    monkeypatch.setenv(ad.A12_ENV, "1")
    with expect_error(ValueError, "zero_draft_pages"):
        t.make()  # the toy model has no device zero: the flag is refused at construction, not ignored
    monkeypatch.setenv(ad.A12_ENV, "0")
    assert t.make()[0]._a12 is None


class ZMtp(t.PMtp):
    def __init__(self, B, context, paged):
        super().__init__(B, context, paged)
        self.zeroed = []

    def zero_draft_pages(self, lane, lo, hi):
        pair, user = self.paged.where(lane)
        self.zeroed.append((lane, lo, hi, self.paged.pools[pair].table[user, lo:hi].tolist()))


class ZDriver(t.PDriver):
    """The toy driver with the real driver's ``on_reserve`` point: after its own ``reserve``, before ``restore`` / any chunk."""

    def prefill_forward(
        self, ids, tag, user=None, start=0, restore=None, on_chunk=None, vision=None, reserve_rows=None, on_reserve=None
    ):
        if on_reserve is None:
            return super().prefill_forward(ids, tag, user, start, restore, on_chunk, vision, reserve_rows)
        pg = self.model.paged
        pg.reserve(user, t.CONTEXT + 128 if reserve_rows is None else reserve_rows)
        self.events.append(("reserved", user))
        on_reserve(t.SimpleNamespace(user=user), pg.take_fresh(user))
        self.events.append(("zeroed", user))
        return super().prefill_forward(ids, tag, user, start, restore, on_chunk, vision, reserve_rows)


def make_z(monkeypatch):
    monkeypatch.setenv(ad.A12_ENV, "1")
    pg = pk.PagedKV(h=t.H, pool_users=t.POOL_USERS, ctx=t.CONTEXT + 128, pool_cls=SharedPairPool)
    model = ZMtp(8, t.CONTEXT, pg)
    drv = ZDriver(model)
    prefix = t.PrefixCache(pg, t.SALT, arena_slots=64, store=t.PStore(drv), grid=t.CH, ladder=())
    a = ad.Qwen4MTPForCausalLM(model, drv, None, 8, t.CONTEXT, mrope=True, ms_cls=None, vision=None, prefix=prefix)
    return a, model, drv, pg


def test_a_cold_and_a_hit_admission_zero_exactly_their_new_pages_before_the_first_chunk(monkeypatch):
    a, model, drv, pg = make_z(monkeypatch)
    A = t.prompt(1, 1000)
    t.call(a, [A])  # cold on lane 0
    ((lane, lo, hi, ids),) = model.zeroed
    assert lane == 0 and lo == 0 and hi > 0 and len(ids) == hi
    assert [e[0] for e in drv.events[:3]] == [
        "reserved",
        "zeroed",
        "prefill",
    ]  # the zero is issued before the first chunk
    a.release_request(0)
    model.zeroed.clear()
    start = t.sched_start(a, A)
    assert start == 768
    t.call(a, [A], starts=[start])  # a hit on the cached prefix: the shared pages are not in the range
    ((lane, lo, hi, ids),) = model.zeroed
    pair, user = pg.where(a.lanes.lane[0])
    mapped = pg.pools[pair].table[user, : pg.pools[pair].mapped[user]].tolist()
    assert (
        lo == start // PAGE and mapped[lo:hi] == ids and not set(ids) & set(mapped[:lo])
    )  # the zero starts after the shared pages
    t.books(a, pg)
