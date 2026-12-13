# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device (ADM-2): evict-then-WAIT admission.  ``SharedPairPool.pin / unpin`` (a reference no lane owns), ``PrefixCache.pin / unpin / begin(pin=) / route_info(promised=)``, and ``AdmissionGate`` (ADMIT = a hold
exists, WAIT = nothing exists and nothing was evicted) on a real ``PagedKV`` with the fake record store of ``test_prefix_cache_no_device``.

Pinned: a pin keeps a cached chain (pages + record) resident and unpin gives it back, the pool books stay ``refs + pins == lane_refs``; the gate promises pages out of free + evictable minus the other holds, counts lanes
per pair, WAITs without touching a single book, keeps a per-pair FIFO inside one pass, sends a request with a resident prefix to its holder pair or makes it wait (until ``wait_budget``), is idempotent per request id, gives
back everything on ``release`` / ttl expiry, and a seeded replay shows the point of it all: every ADMITted request binds with exactly the hit it was told and never meets ``PoolFull``.  ``mutants_p3h_v10.py`` breaks
each rule once."""

import collections
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_prefix_cache_no_device as tp  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv as pk  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.driver import plan_chunks  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.admission import (  # noqa: E402
    ADMIT,
    WAIT,
    AdmissionGate,
    check_pool_holds_a_request,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import (  # noqa: E402
    PAGE,
    PoolFull,
    pages_needed,
    reserved_pages,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.prefix_cache import PrefixCache  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.prefix_index import page_keys  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.shared_pool import SharedPairPool  # noqa: E402

toks, SALT, CTX = tp.toks, tp.SALT, tp.CTX
CONTEXT = CTX - 128  # the model's max_model_len (the pool's ctx is 128 more)


def P(v, tail=50, pages=32):
    """A prompt: ``pages`` full pages of token ``v`` + ``tail`` tokens.  32 pages + tail: ONE record (at 4096), a 4146-token prompt needs 33 pages with max_tokens 64."""
    return toks((v, pages), tail=tail)


class Rig:
    """Two pairs x two lanes, ``data_pages`` data pages per pair, the gate on top; ``bound`` = the lanes with a live request (the adapter's tags)."""

    def __init__(self, data_pages=80, arena=8, **gate_kw):
        self.kv = pk.PagedKV(
            h=2, pool_users=4, ctx=CTX, pages_per_pair=reserved_pages(4) + data_pages, pool_cls=SharedPairPool
        )
        self.store = tp.Store()
        self.cache = PrefixCache(self.kv, SALT, arena_slots=arena, store=self.store)
        self.now, self.bound, self.adm = 0.0, {}, {}
        self.gate = AdmissionGate(self.cache, CONTEXT, lambda: list(self.bound), clock=lambda: self.now, **gate_kw)

    def ask(self, rid, t, max_tokens=64, mm=()):
        a = self.gate.admit(rid, t, max_tokens, mm)
        if a.verdict == ADMIT:
            self.adm[rid] = (a, t)
        return a

    def cached(self, t, lane=0):
        """A finished request: its chain + record stay in the index of the lane's pair."""
        h, _ = tp.prefill(self.cache, self.store, lane, t, req="warmup")
        self.kv.release(lane)
        return h

    def bind(self, rid, start_pos=None):
        """The adapter's bind: take the hold, an idle lane of its pair, ``begin(pin=)`` with the scheduler's ``start_pos`` (default: the hit the gate told; vLLM stage A: 0), the cold plan's chunks from ``h.start``, commit."""
        a, t = self.adm.pop(rid)
        hold = self.gate.take(rid)
        lane = next(l for l in range(2 * hold.pair, 2 * hold.pair + 2) if l not in self.bound)
        keys = page_keys(t, SALT)
        h = self.cache.begin(
            lane, t, a.hit_tokens if start_pos is None else start_pos, hold.tokens, req=rid, pin=hold.pin
        )
        self.bound[
            lane
        ] = rid  # the lane has its own pages now: the hold is over (the adapter's ``finally`` after ``_begin_rows``)
        self.gate.release(rid)
        self.store.want[lane] = (keys, h.start)
        self.cache.restore(h, lane)
        for ch in plan_chunks(len(t), 4096, slot_rows=CTX, start=h.start):
            self.store.cur[lane] = (keys, ch.end)
            self.cache.on_chunk(h, ch.end, lane)
        self.cache.commit(h)
        return h, lane

    def finish(self, lane):
        self.kv.release(lane)
        del self.bound[lane]

    def audit(self):
        self.cache.check()
        self.gate.check()
        for p in self.kv.pools:
            p.check()


def snap(r):
    """Every book a WAIT must leave alone."""
    return (
        [
            (sorted(p.free), p.lane_refs.tolist(), p.pins.tolist(), sorted(i.nodes), i.evicted)
            for p, i in zip(r.kv.pools, r.cache.idx)
        ],
        dict(r.cache.arena.bound),
        dict(r.cache.arena.pins),
        dict(r.cache.S),
        r.kv.version,
    )


# ---------------------------------------------------------------------------------------------------------------------- pool pins
def test_pool_pin_keeps_cached_pages_resident_and_unpin_gives_them_back():
    r = Rig()
    r.cached(P(1))
    pool, idx = r.kv.pools[0], r.cache.idx[0]
    pages = [n.page for n in idx.match(page_keys(P(1), SALT))]
    assert len(pages) == 32 and pool.evictable() == 32
    pool.pin(pages)
    assert pool.evictable() == 0 and (pool.pins[pages] == 1).all() and (pool.lane_refs[pages] == 1).all()
    pool.check()
    assert idx.evict(100) == 0 and len(idx) == 32  # nothing to evict: every page is referenced
    pool.pin(pages[:5])  # pins count
    assert (pool.pins[pages[:5]] == 2).all()
    pool.unpin(pages[:5])
    assert pool.evictable() == 0
    pool.unpin(pages)
    assert pool.evictable() == 32 and not pool.pins.any() and not pool.lane_refs.any()
    pool.check()
    assert idx.evict(100) == 32  # evictable again


def test_pool_pin_refuses_pages_that_are_not_cached_data_and_unpin_of_an_unpinned_page(expect_error):
    r = Rig()
    r.cached(P(1))
    pool = r.kv.pools[0]
    pages = [n.page for n in r.cache.idx[0].match(page_keys(P(1), SALT))]
    with expect_error(ValueError, "not distinct cached data pages"):
        pool.pin([0])  # reserved page
    with expect_error(ValueError, "not distinct cached data pages"):
        pool.pin([int(pool.free[0])])  # a free page: nothing cached in it
    with expect_error(ValueError, "not distinct cached data pages"):
        pool.pin([pages[0], pages[0]])
    with expect_error(RuntimeError, "not pinned"):
        pool.unpin(pages[:1])
    assert not pool.pins.any() and not pool.lane_refs.any()


def test_pool_pin_survives_the_release_of_the_lane_that_maps_the_page():
    r = Rig()
    h, _ = tp.prefill(r.cache, r.store, 0, P(1), req="a")  # lane 0 maps the chain
    pool = r.kv.pools[0]
    pages = [n.page for n in r.cache.idx[0].match(page_keys(P(1), SALT))]
    pool.pin(pages)
    r.kv.release(0)
    assert pool.evictable() == 0 and (pool.lane_refs[pages] == 1).all()  # the lane left, the pin stayed
    pool.check()
    pool.unpin(pages)
    assert pool.evictable() == 32
    pool.check()


# ---------------------------------------------------------------------------------------------------------------------- prefix cache: pin / begin(pin=) / route_info(promised=)
def test_cache_pin_is_the_hit_begin_would_serve_and_pins_its_record():
    r = Rig()
    r.cached(P(1))
    c = r.cache
    pin = c.pin(0, P(1))
    assert pin.pair == 0 and pin.resume == c.confirm(P(1)) == 4096 and len(pin.pages) == 32 and pin.rkey is not None
    assert c.arena.pins[pin.rkey] == 1 and (r.kv.pools[0].pins[pin.pages] == 1).all()
    c.unpin(pin)
    assert not c.arena.pins and not r.kv.pools[0].pins.any()
    miss = c.pin(1, P(1))  # the other pair has nothing
    assert miss.resume == 0 and miss.pages == [] and miss.rkey is None
    c.unpin(miss)
    short = c.pin(0, P(1), cap=4000)  # a cap below the record: nothing
    assert short.resume == 0 and short.pages == []
    c.check()


def test_cache_begin_gives_the_pin_back_once_the_lane_owns_its_references_and_keeps_it_on_poolfull(expect_error):
    r = Rig()
    r.cached(P(1))
    c, pool = r.cache, r.kv.pools[0]
    pin = c.pin(0, P(1))
    h = c.begin(0, P(1), 4096, 4146 + 64, pin=pin)
    assert h.start == 4096 and not pool.pins.any() and (pool.lane_refs[pin.pages] == 1).all()  # the lane's own now
    assert c.arena.pins[pin.rkey] == 1  # begin's own pin of the record (the hold's is gone)
    c.abort(h)
    r.kv.release(0)
    c.check()
    pin = c.pin(0, P(1))
    r.kv.reserve(1, 48 * PAGE - 2)  # eats the pair's 48 free pages: the chain is pinned, nothing is evictable
    with expect_error(PoolFull, "more pages needed"):
        c.begin(0, P(1), 4096, 4146 + 64, pin=pin)
    assert (pool.pins[pin.pages] == 1).all() and c.arena.pins[pin.rkey] == 1  # the caller releases the hold
    c.unpin(pin)
    r.kv.release(1)
    r.audit()


def test_route_info_subtracts_the_pages_promised_to_holds():
    r = Rig(data_pages=40)
    c = r.cache
    t = P(7, tail=10)
    assert c.route_info(t, None, 4146 + 64) == [(0, True), (0, True)]  # 33 pages out of 40
    assert c.route_info(t, None, 4146 + 64, promised=[8, 0]) == [(0, False), (0, True)]
    assert c.route_info(t, None, 4146 + 64, promised=[7, 7]) == [(0, True), (0, True)]
    assert c.route_info(t, None, 4146 + 64, promised=None) == c.route_info(t, None, 4146 + 64, promised=[0, 0])


# ---------------------------------------------------------------------------------------------------------------------- the gate
def test_cold_requests_get_a_hold_that_counts_a_lane_and_promises_pages():
    r = Rig()
    a1 = r.ask("r1", P(1))
    assert (a1.verdict, a1.pair, a1.hit_tokens, a1.reason) == (ADMIT, 0, 0, "ok")
    assert r.gate.holds["r1"].pages == 33 and r.gate.holds["r1"].tokens == 4146 + 64 and r.gate.holds["r1"].pin is None
    assert r.gate._promised() == [33, 0] and r.gate._lanes_free() == [1, 2]
    a2 = r.ask("r2", P(2))
    assert a2.pair == 1  # the pair with the most free lanes
    a3, a4 = r.ask("r3", P(3)), r.ask("r4", P(4))
    assert {a3.pair, a4.pair} == {0, 1} and r.gate._lanes_free() == [0, 0] and r.gate._promised() == [66, 66]
    r.gate.begin_pass()
    w = r.ask("r5", P(5))
    assert (w.verdict, w.pair, w.hit_tokens, w.reason) == (WAIT, None, 0, "lanes")
    r.gate.check()
    assert r.gate.S["admitted"] == 4 and r.gate.S["waited"] == 1 and r.gate.S["would_refuse"] == 1


def test_bound_lanes_count_like_holds():
    r = Rig()
    r.bound = {0: "x", 1: "y", 2: "z"}  # three live requests
    assert r.gate._lanes_free() == [0, 1]
    a = r.ask("r1", P(1))
    assert a.pair == 1 and r.gate._lanes_free() == [0, 0]
    r.gate.begin_pass()
    assert r.ask("r2", P(2)).reason == "lanes"


def test_wait_for_pages_changes_no_book_and_blocks_the_pairs_for_the_rest_of_the_pass():
    r = Rig()
    r.cached(P(9))  # 32 cached pages on pair 0
    big = P(1, tail=50)
    assert r.ask("big1", big, max_tokens=4096).pair in (0, 1)  # 65 pages
    assert r.ask("big2", P(2), max_tokens=4096).pair in (0, 1)
    assert r.gate._lanes_free() == [1, 1]
    before = snap(r)
    r.gate.begin_pass()
    w = r.ask("big3", P(3), max_tokens=4096)
    assert (w.verdict, w.reason) == (WAIT, "pages") and snap(r) == before  # a WAIT touches nothing
    small = r.ask("small", toks((4, 4), tail=88), max_tokens=10)  # 5 pages: would fit, but big3 is ahead of it
    assert (small.verdict, small.reason) == (WAIT, "order") and snap(r) == before
    r.gate.begin_pass()  # the next pass: the FIFO state starts over
    assert r.ask("small", toks((4, 4), tail=88), max_tokens=10).verdict == ADMIT
    r.gate.check()


def test_the_admit_log_says_where_the_waiting_time_went(caplog):
    r = Rig()
    r.cached(P(9))
    r.ask("big1", P(1, tail=50), max_tokens=4096)
    r.ask("big2", P(2), max_tokens=4096)
    for t, name, toks_ in ((10.0, "big3", P(3)), (13.0, "big3", P(3))):  # pages: 3 s from the first to the last ask
        r.now = t
        r.gate.begin_pass()
        assert r.ask(name, toks_, max_tokens=4096).reason == "pages"
    r.now = 14.0
    r.gate.release("big1")
    r.gate.begin_pass()
    with caplog.at_level("INFO", logger="vllm.qwen4.admission"):
        assert r.ask("big3", P(3), max_tokens=4096).verdict == ADMIT
    assert "wait_s=4.00 why=pages:4.0" in caplog.text and "big3" not in r.gate._why
    r.audit()


def test_a_request_passes_a_waiting_one_on_the_other_pair_but_never_on_its_pair():
    r = Rig()
    r.cached(P(1))  # pair 0 holds the chain
    r.bound = {2: "x"}  # one live lane on pair 1: both pairs have the same free lanes after the next hold
    r.gate.begin_pass()
    assert r.ask("h0", P(5)).pair == 0 and r.gate._lanes_free() == [1, 1]  # 33 of pair 0's 80 pages promised
    r.gate.begin_pass()
    w = r.ask("w", P(1), max_tokens=6092)  # a hit on pair 0 that needs 48 fresh pages there: 15 are left
    assert (w.verdict, w.reason) == (WAIT, "pages")
    c = r.ask("c", toks((4, 4), tail=88), max_tokens=10)  # 5 pages: fits pair 0 too, but w is ahead of it there
    assert (c.verdict, c.pair) == (ADMIT, 1)
    r.gate.check()


def test_a_taken_hold_stays_counted_and_is_never_expired_until_it_is_released():
    r = Rig(ttl=100.0)
    r.ask("r1", P(1))
    x = r.gate.take("r1")
    assert x is r.gate.holds["r1"] and x.taken and r.gate.S["bound"] == 1
    assert r.gate.take("r1") is x and r.gate.S["bound"] == 1 and r.gate.take("nobody") is None
    assert r.gate._lanes_free() == [1, 2] and r.gate._promised() == [33, 0]  # still counted: the bind is under way
    r.now = 1000.0
    r.gate.begin_pass()
    assert "r1" in r.gate.holds and r.gate.S["expired"] == 0
    r.gate.check()
    r.gate.release("r1")
    assert not r.gate.holds and r.gate._lanes_free() == [2, 2]


def test_the_mtp_rows_are_part_of_the_pages_a_hold_promises():
    r = Rig()
    t = P(1)  # 4146 tokens
    r.ask("a", t, max_tokens=128 * 33 - 1 - len(t))  # 4223 rows + the 2 MTP rows = 4225: 34 pages (33 without them)
    assert r.gate.holds["a"].tokens == 4223 and r.gate.holds["a"].pages == 34


def test_boot_refuses_a_pool_that_cannot_hold_one_full_request(expect_error):
    ok = Rig(data_pages=160)  # CONTEXT + 2 rows = 160 pages of 128
    check_pool_holds_a_request(ok.kv, CONTEXT)
    with expect_error(ValueError, "159 data pages, one request of max_model_len 20352 needs 160"):
        check_pool_holds_a_request(Rig(data_pages=159).kv, CONTEXT)
    uneven = Rig(data_pages=160)
    uneven.kv.pools[1].n_pages -= 1  # the smallest pool decides
    with expect_error(ValueError, "159 data pages"):
        check_pool_holds_a_request(uneven.kv, CONTEXT)


def test_admit_promises_but_evicts_nothing_and_the_bind_evicts_what_it_needs():
    r = Rig()
    r.cached(P(9))
    idx = r.cache.idx[0]
    assert (
        r.ask("a", P(1), max_tokens=4096).pair == 0 and len(idx) == 32
    )  # 65 pages promised out of 48 free + 32 evictable
    assert r.gate._promised() == [65, 0]
    h, lane = r.bind("a")
    assert lane // 2 == 0 and idx.evicted == 17  # 17 pages short of the free list: the leaf-first eviction at the bind
    assert len(idx) == 15 + 32  # what is left of the old chain + the new request's own
    r.audit()


def test_admit_is_idempotent_per_request_id():
    r = Rig()
    a = r.ask("r1", P(1))
    again = r.gate.admit("r1", P(1), 64)
    assert (again.verdict, again.pair, again.hit_tokens, again.reason) == (ADMIT, a.pair, 0, "held")
    assert len(r.gate.holds) == 1 and r.gate._promised() == [33, 0] and r.gate.S["admitted"] == 1


def test_release_gives_back_lane_pages_and_pins_and_is_idempotent():
    r = Rig()
    r.cached(P(1))
    a = r.ask("r1", P(1))
    pin = r.gate.holds["r1"].pin
    assert a.hit_tokens == 4096 and (r.kv.pools[0].pins[pin.pages] == 1).all()
    r.gate.release("r1")
    assert not r.gate.holds and not r.kv.pools[0].pins.any() and not r.cache.arena.pins
    assert r.gate._promised() == [0, 0] and r.gate._lanes_free() == [2, 2]
    r.gate.release("r1")
    r.gate.release("never-asked")
    assert r.gate.S["released"] == 1
    r.audit()


def test_a_hold_that_never_binds_expires_after_its_ttl():
    r = Rig(ttl=100.0)
    r.cached(P(1))
    r.ask("r1", P(1))
    r.now = 99.0
    r.gate.begin_pass()
    assert "r1" in r.gate.holds
    r.now = 101.0
    r.gate.begin_pass()
    assert not r.gate.holds and r.gate.S["expired"] == 1 and not r.kv.pools[0].pins.any() and not r.cache.arena.pins
    r.audit()


def test_a_request_with_a_resident_prefix_goes_to_its_holder_pair_or_waits_for_it():
    r = Rig()
    r.cached(P(1))  # pair 0 holds the chain
    r.bound = {0: "x", 1: "y"}  # both lanes of pair 0 are busy, pair 1 is idle
    before = snap(r)
    r.gate.begin_pass()
    w = r.ask("r1", P(1))
    assert (w.verdict, w.reason) == (WAIT, "lanes") and snap(
        r
    ) == before  # running it cold on pair 1 would lose the hit the scheduler counted
    del r.bound[1]
    r.gate.begin_pass()  # the WAIT above blocked the holder pair for the rest of ITS pass
    a = r.ask("r1", P(1))
    assert (a.verdict, a.pair, a.hit_tokens) == (ADMIT, 0, 4096)
    assert r.gate.holds["r1"].pages == 1  # 33 pages - the 32 pinned ones
    r.gate.check()


def test_wait_budget_lets_a_waiting_hit_run_cold_on_the_other_pair():
    r = Rig(wait_budget=5.0)
    r.cached(P(1))
    r.bound = {0: "x", 1: "y"}
    r.gate.begin_pass()
    assert r.ask("r1", P(1)).verdict == WAIT
    r.now = 4.0
    r.gate.begin_pass()
    assert r.ask("r1", P(1)).verdict == WAIT  # not yet
    r.now = 6.0
    r.gate.begin_pass()
    a = r.ask("r1", P(1))
    assert (a.verdict, a.pair, a.hit_tokens) == (ADMIT, 1, 0) and r.gate.holds["r1"].pin is None
    assert r.gate.holds["r1"].pages == 33  # cold: the hit is not counted for it any more (the scheduler is told 0)


def test_wait_per_token_budget_is_the_cost_of_reprefilling_the_hit():
    r = Rig(wait_per_token=0.001)  # the 4096-token hit may be waited for 4.096 s
    r.cached(P(1))
    r.bound = {0: "x", 1: "y"}
    r.gate.begin_pass()
    assert r.ask("r1", P(1)).verdict == WAIT
    r.now = 4.0
    r.gate.begin_pass()
    assert r.ask("r1", P(1)).verdict == WAIT  # not yet
    r.now = 4.2
    r.gate.begin_pass()
    a = r.ask("r1", P(1))
    assert (a.verdict, a.pair, a.hit_tokens) == (ADMIT, 1, 0)


def test_balance_rotates_cold_requests_over_tied_pairs_and_off_keeps_pair_zero():
    for balance, want in ((False, [0, 0, 0]), (True, [0, 1, 0])):
        r = Rig(balance=balance)
        got = []
        for i in range(3):
            r.gate.begin_pass()
            got.append(r.ask(f"c{i}", P(20 + i)).pair)
            r.gate.release(f"c{i}")  # idle again: both pairs tie on lanes every time (the probe's sequential warm-up)
        assert got == want, (balance, got)


def test_images_never_hit_and_may_go_to_any_pair():
    r = Rig()
    r.cached(P(1))
    r.bound = {0: "x", 1: "y"}  # the holder pair is busy
    a = r.ask("r1", P(1), mm=(object(),))
    assert (a.verdict, a.pair, a.hit_tokens) == (ADMIT, 1, 0) and r.gate.holds["r1"].pin is None


def test_the_hold_pins_the_hit_chain_against_eviction_by_other_requests():
    r = Rig()
    r.cached(P(1))
    r.bound = {2: "x", 3: "y"}  # pair 1 is busy: everything goes to pair 0
    a = r.ask("hit", P(1))
    pool, pin = r.kv.pools[0], r.gate.holds["hit"].pin
    assert a.pair == 0 and a.hit_tokens == 4096 and pool.evictable() == 0
    r.gate.begin_pass()
    assert (
        r.ask("big", P(2, tail=0), max_tokens=48 * PAGE - 4096 - 2).verdict == WAIT
    )  # 48 pages: only fits if the pinned chain were evicted
    assert len(r.cache.idx[0]) == 32
    r.gate.release("hit")  # the hit request left: its chain is evictable again, the big one fits
    r.gate.begin_pass()
    assert r.ask("big", P(2, tail=0), max_tokens=48 * PAGE - 4096 - 2).pair == 0
    r.audit()


def test_bind_with_the_hold_serves_the_told_hit_and_the_pins_are_balanced():
    r = Rig()
    r.cached(P(1))
    a = r.ask("r1", P(1))
    pool = r.kv.pools[0]
    h, lane = r.bind("r1")
    assert (lane // 2, h.start, h.positions) == (0, 4096, []) and h.start == a.hit_tokens
    assert not pool.pins.any() and r.cache.S["phantom"] == 0 and r.gate.S["bound"] == 1 and not r.gate.holds
    r.audit()
    r.finish(lane)
    r.audit()


def test_two_holds_on_one_chain_each_keep_their_own_pin():
    r = Rig()
    r.cached(P(1))
    r.ask("r1", P(1, tail=10))
    r.ask("r2", P(1, tail=20))
    pool = r.kv.pools[0]
    pages = r.gate.holds["r1"].pin.pages
    assert pages == r.gate.holds["r2"].pin.pages and (pool.pins[pages] == 2).all()
    r.gate.release("r1")
    assert (pool.pins[pages] == 1).all()
    h, lane = r.bind("r2")
    assert h.start == 4096 and not pool.pins.any()
    r.audit()


def test_requests_that_can_never_run_are_refused_not_made_to_wait(expect_error):
    r = Rig(data_pages=20)
    with expect_error(ValueError, "can never fit"):
        r.ask("r1", P(1))  # 33 pages, the pair has 20
    with expect_error(ValueError, "cannot be admitted"):
        r.ask("r2", np.zeros(CONTEXT, dtype=np.int64))  # no room for a token
    with expect_error(ValueError, "cannot be admitted"):
        r.ask("r3", np.zeros(0, dtype=np.int64))
    assert not r.gate.holds and not r.gate.first_ask


def test_max_tokens_none_and_oversized_max_tokens_reserve_the_room_left():
    r = Rig(data_pages=200)
    t = P(1)
    a, b = r.ask("a", t, max_tokens=None), r.ask("b", t, max_tokens=10**9)
    assert r.gate.holds["a"].tokens == r.gate.holds["b"].tokens == CONTEXT and a.verdict == b.verdict == ADMIT


# ---------------------------------------------------------------------------------------------------------------------- audit B-2 / B-3
def test_the_hold_serves_its_pinned_chain_when_the_scheduler_starts_the_request_at_zero():
    """B-3: the hold promised ``need - pinned chain`` pages; vLLM stage A starts every request at 0.  The pinned chain is served anyway (and the books balance)."""
    r = Rig(data_pages=72, arena=8)
    r.bound[2], r.bound[3] = "x", "y"  # pair 1 is busy: everything goes to pair 0
    r.cached(P(1))  # 32 pages stay cached, 40 free
    D2 = toks((1, 32), (2, 32), tail=50)
    a = r.ask("d2", D2)
    hold = r.gate.holds["d2"]
    assert (
        a.verdict == ADMIT
        and a.hit_tokens == 4096
        and hold.pages == pages_needed(len(D2) + 64 + pk.EXTRA) - 32
        and hold.pages > 32
    )
    h, lane = r.bind("d2", 0)  # no PoolFull: it needs exactly what it was promised
    assert h.start == 4096 and r.cache.S["phantom"] == 0 and h.ledger["hit"] == 4096
    r.audit()
    r.finish(lane)
    r.audit()


def test_a_start_pos_deeper_than_the_holds_pin_is_honoured_when_the_cache_grew_since_the_admit():
    """B-3: the cap of a pinned begin is max(start_pos, pin.resume), not the pin alone: the admit told 4096 (one record), another request committed the chain to 8192 before the scheduler started this one at 8192 (its
    confirm is deeper now).  Serving 4096 would recompute 4096 tokens the scheduler counted as computed."""
    r = Rig(data_pages=140, arena=8)
    r.bound[2], r.bound[3] = "x", "y"  # pair 1 is busy: everything goes to pair 0
    r.cached(P(1))  # 32 pages, a record at 4096
    D = toks((1, 64), tail=50)
    a = r.ask("d", D)
    assert a.verdict == ADMIT and a.hit_tokens == 4096 and r.gate.holds["d"].pin.resume == 4096
    r.cached(
        toks((1, 64), tail=60), lane=1
    )  # a cold twin commits records at 4096 and 8192 while the hold pins the first 32 pages
    h, lane = r.bind("d", 8192)
    assert h.start == 8192 and r.cache.S["phantom"] == 0
    r.audit()
    r.finish(lane)
    r.audit()


def test_overlapping_cold_twins_leave_the_gate_no_pages_it_cannot_get():
    """B-2: two cold prefills of one prefix at once, the longer one commits under the shorter one's pages; when the short one is done its 32 pages are unreferenced but stuck under the long one's tail.  The gate must not
    count them: a request that needs them WAITs and is admitted (and binds) when the long one is done."""
    r = Rig(data_pages=118, arena=8)
    r.bound[2], r.bound[3] = "x", "y"
    short, long_ = P(1, tail=50), toks((1, 32), (2, 32), tail=50)
    hs = []
    for lane, t in ((0, short), (1, long_)):
        keys = page_keys(t, SALT)
        hs.append((lane, keys, r.cache.begin(lane, t, 0, len(t) + 64, req=f"t{lane}")))
        r.bound[lane] = f"t{lane}"
    for lane, keys, h in hs:
        for end in range(4096, len(P(1)) if lane == 0 else len(long_), 4096):
            r.store.cur[lane] = (keys, end)
            r.cache.on_chunk(h, end, lane)
        r.cache.commit(h)
    r.finish(0)  # the short twin is done: the shared prefix is unreferenced but the long twin's tail hangs under it
    pool, idx = r.kv.pools[0], r.cache.idx[0]
    assert idx.n_unref == 32 and idx.evictable == 0 and pool.evictable() == 0
    E = toks((7, 32), tail=50)  # 33 pages: free (21) + the 32 "unreferenced" ones would cover it, free alone does not
    assert len(pool.free) < 33
    r.gate.begin_pass()
    a = r.ask("e", E)
    assert a.verdict == WAIT
    assert not r.cache.route_info(E, None, len(E) + 64)[0][1], "route_info counts the stuck pages as evictable"
    r.audit()
    r.finish(1)  # the long twin is done: everything is evictable
    assert r.cache.route_info(E, None, len(E) + 64)[0][1]
    r.gate.begin_pass()
    assert r.ask("e", E).verdict == ADMIT
    h, lane = r.bind("e", 0)  # binds (evicts what it needs)
    r.audit()


# ---------------------------------------------------------------------------------------------------------------------- the point of it
def request_for(rng, data_pages):
    """(tokens, max_tokens) of a random request that can fit a pair's pool at all."""
    v, tail = rng.choice([1, 2, 3]), rng.choice([1, 20, 50, 100])
    t = rng.choice([P(v, tail), P(v, tail), P(v, tail, pages=64), P(v, tail, pages=3)])
    if pages_needed(len(t) + 1 + pk.EXTRA) > data_pages:
        t = P(v, tail)
    mt = rng.choice([1, 64, 500, 3000])
    return t, (mt if pages_needed(len(t) + mt + pk.EXTRA) <= data_pages else 1)


SEEDS = 400  # A-9: the first counterexample of the audit was seed 24 (27 s on a loaded box)


def test_seeded_replay_every_admitted_request_binds_with_the_hit_it_was_told_and_never_meets_poolfull():
    admitted = waited = hits = evicted = 0
    why = collections.Counter()
    for seed in range(SEEDS):
        rng = random.Random(seed)
        data = rng.choice([40, 70, 80, 100])
        r = Rig(data_pages=data, arena=rng.choice([2, 4, 8]))
        waiting, ready, n = [], [], 0
        for _ in range(160):
            op = rng.choice(["arrive", "arrive", "pass", "pass", "bind", "bind", "finish", "abort", "tick"])
            if op == "arrive":
                n += 1
                waiting.append((f"q{n}", *request_for(rng, data)))
            elif op == "pass":
                r.gate.begin_pass()
                for item in list(waiting):
                    a = r.ask(item[0], item[1], item[2])
                    if a.verdict == ADMIT:
                        waiting.remove(item)
                        ready.append(item[0])
                        admitted += 1
                    else:
                        waited += 1
                        why[a.reason] += 1
            elif op == "bind" and ready:
                rid = ready.pop(rng.randrange(len(ready)))
                told = r.adm[rid][0].hit_tokens
                sp = rng.choice(
                    [None, 0, told // 2 // PAGE * PAGE]
                )  # B-3: the scheduler's own start (vLLM stage A: always 0; stage B: whatever its hash hit gives, never above told)
                h, lane = r.bind(rid, sp)  # a PoolFull here is the failure the gate exists to prevent
                assert (
                    h.start >= told
                ), "the hold's pinned chain was not served: the hit the scheduler was told is not the hit the prefill served"
                hits += told > 0
            elif op == "finish" and r.bound:
                r.finish(rng.choice(sorted(r.bound)))
            elif op == "abort" and ready:
                rid = ready.pop(rng.randrange(len(ready)))
                del r.adm[rid]
                r.gate.release(rid)
            elif op == "tick":
                r.now += rng.uniform(0, 3)
            r.audit()
        for rid in ready:
            r.gate.release(rid)
        for lane in sorted(r.bound):
            r.finish(lane)
        r.audit()
        assert not r.gate.holds and not any(p.pins.any() for p in r.kv.pools) and not r.cache.arena.pins
        evicted += sum(i.evicted for i in r.cache.idx)
        assert (
            r.cache.S["phantom"] == 0
        )  # (wrong_pair is not zero by design: a cold request admitted before a twin committed on the other pair runs cold, as it was told)
    assert admitted > 150 and waited > 100 and hits > 10 and evicted > 100  # the replay exercised all four
    assert why["pages"] > 20 and why["lanes"] > 20 and why["order"] > 5, why
