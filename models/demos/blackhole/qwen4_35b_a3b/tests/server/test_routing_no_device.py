# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device (ADM-1): per-DP-pair routing of a prefill.  ``routing.pick_pair`` (pure rule, exhaustive over a small domain against an independent oracle), ``LaneTable.to_lane`` (the relabel keeps every slot on a
distinct lane and moves nothing else), ``PrefixCache.route_info`` (pure per-pair resume + fits), and the adapter flow built on them (``prefill_forward`` puts a request on the pair that holds its chain by relabelling idle
slots, never a live one, never another row of the same call).  ``mutants_p3h_v9.py`` breaks each rule once."""

import itertools
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_mtp as fk  # noqa: E402
import test_adapter_prefix_host as t  # noqa: E402

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.lanes import LaneTable  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import reserved_pages  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.routing import pick_pair  # noqa: E402

prompt, call, first, cold_first, sched_start, books, idle, make = (
    t.prompt,
    t.call,
    t.first,
    t.cold_first,
    t.sched_start,
    t.books,
    t.idle,
    t.make,
)


# ------------------------------------------------------------------------------------------------------------------------ pure rule


def oracle(resume, usable, prefer):
    ranked = sorted((p for p in range(len(resume)) if usable[p]), key=lambda p: (-resume[p], p != prefer, p))
    return ranked[0] if ranked else None


def test_pick_pair_is_the_independent_oracle_over_a_small_domain():
    n = 0
    for resume in itertools.product((0, 1, 2, 3), repeat=2):
        for usable in itertools.product((False, True), repeat=2):
            for prefer in (0, 1):
                assert pick_pair(resume, usable, prefer) == oracle(resume, usable, prefer)
                n += 1
    assert n == 128
    assert pick_pair((0, 768), (True, True), 0) == 1  # the holder wins over the slot's own pair
    assert (
        pick_pair((768, 768), (True, True), 1) == 1 and pick_pair((0, 0), (True, True), 1) == 1
    )  # a tie keeps the slot's pair
    assert (
        pick_pair((0, 768), (True, False), 0) == 0 and pick_pair((0, 768), (False, False), 0) is None
    )  # the holder cannot take it: the other pair, cold; none: None
    assert pick_pair((0, 0), (False, True), 0) == 1  # the slot's own pair has no pages: move
    assert pick_pair((0, 0, 512), (True, True, True), 0) == 2  # not tied to two pairs


# ------------------------------------------------------------------------------------------------------------------------ lane table


def test_to_lane_swaps_labels_and_moves_nothing_else():
    rng = random.Random(3)
    for n in (4, 8, 16):
        tbl = LaneTable(n)
        for _ in range(200):
            if rng.random() < 0.3:
                perm = list(range(n))
                rng.shuffle(perm)
                tbl.remap(perm)
            old, slot, lane = list(tbl.lane), rng.randrange(n), rng.randrange(n)
            other = tbl.to_lane(slot, lane)
            assert tbl.lane[slot] == lane and sorted(tbl.lane) == list(range(n))
            assert old[other] == lane and tbl.lane[other] == old[slot]  # the previous holder got the slot's old lane
            assert all(tbl.lane[i] == old[i] for i in range(n) if i not in (slot, other))
            if lane == old[slot]:
                assert other == slot and tbl.lane == old  # already there: nothing changes


# ------------------------------------------------------------------------------------------------------------------------ route_info


def test_route_info_is_pure_per_pair_and_counts_the_pages_a_reservation_can_get():
    a, model, drv, pg = make(
        pages=reserved_pages(t.POOL_USERS) + 40
    )  # 40 data pages per pair: one lane's whole context (33) fits, two do not
    A = prompt(1, 1000)
    call(a, [A], slots=[4])  # lane 4 = pair 1: the chain lives there
    a.release_request(4)
    call(a, [prompt(3, 700)], slots=[0])  # a live request takes pair 0's pages
    S0, lru = dict(a.prefix.S), [(n.key, n.last_use) for idx in a.prefix.idx for n in idx.nodes.values()]
    free0 = [len(p.free) for p in pg.pools]
    assert a.prefix.route_info(A, 896, a.context)[0] == (0, False)  # 40 - 33 = 7 free, nothing evictable on pair 0
    assert a.prefix.route_info(A, 896, a.context)[1] == (
        768,
        True,
    )  # the chain's own pages do not count as evictable for its reservation, and it still fits
    assert a.prefix.route_info(A, 0, a.context)[1][0] == 0  # capped at the scheduler's start_pos
    assert a.prefix.route_info(prompt(2, 1000), 896, a.context) == [(0, False), (0, True)]
    assert dict(a.prefix.S) == S0 and [len(p.free) for p in pg.pools] == free0  # pure
    assert [(n.key, n.last_use) for idx in a.prefix.idx for n in idx.nodes.values()] == lru  # no LRU touch
    assert not a.prefix.arena.pins
    a.release_request(0)


def test_route_info_does_not_count_the_hit_chain_as_evictable_for_its_own_reservation():
    a, model, drv, pg = make(pages=reserved_pages(t.POOL_USERS) + 60)  # 60 data pages on pair 1
    A = prompt(1, 1000)
    call(a, [A], slots=[4])
    a.release_request(4)  # chain A: 6 held pages, unreferenced = evictable
    call(a, [prompt(3, 700)], slots=[5])  # a live lane maps 33 pages: 60 - 6 - 33 = 21 free
    assert len(pg.pools[1].free) == 21 and pg.pools[1].evictable() == 6
    # A resumes on pair 1: 27 fresh pages needed, 21 free, and its own 6 pages are SHARED (not evictable for it): no fit.  Counting them as evictable would say 27 >= 27.
    assert a.prefix.route_info(A, 896, a.context)[1] == (768, False)
    assert a.prefix.route_info(prompt(2, 300), 0, 3000)[1] == (
        0,
        True,
    )  # a smaller reservation of a cold request: 6 evictable + 21 free is enough there
    a.release_request(5)


# ------------------------------------------------------------------------------------------------------------------------ the adapter


def pair_of(a, slot):
    return a.lanes.lane[slot] // a.paged.h


def prime(a, p, slot):
    call(a, [p], slots=[slot])
    a.release_request(slot)


def test_a_request_is_relabelled_onto_the_pair_that_holds_its_chain_and_hits_equal_cold():
    a, model, drv, pg = make()
    A = prompt(11, 1000)
    prime(a, A, 4)  # the chain is on pair 1 (lane 4)
    start = sched_start(a, A)
    assert start == 768
    drv.ran.clear()
    assert first(call(a, [A], starts=[start], slots=[0])) == [cold_first(A)]  # the plugin's slot 0 is a lane of pair 0
    assert pair_of(a, 0) == 1 and sorted(a.lanes.lane) == list(
        range(8)
    )  # slot 0 now maps into pair 1; slot 4's old label moved with the swap
    assert (
        drv.ran == [(768, 1000)]
        and a.prefix.S["hit"] == 768
        and a.prefix.S["phantom"] == 0
        and a.prefix.S["wrong_pair"] == 0
    )
    a.release_request(0)
    idle(a, pg)


def test_no_relabel_without_a_reason_and_a_start_zero_row_keeps_the_plugins_slot():
    a, model, drv, pg = make()
    A = prompt(12, 1000)
    prime(a, A, 0)  # chain on pair 0
    call(a, [A], starts=[sched_start(a, A)], slots=[1])
    assert a.lanes.lane == list(range(8))  # the holder IS the slot's pair: identity
    a.release_request(1)
    call(a, [prompt(13, 300)], slots=[5])  # a miss on pair 1 stays on pair 1
    call(a, [A], starts=[0], slots=[6])  # APC off: start 0 = no resume, nothing to route for
    assert a.lanes.lane == list(range(8)) and a.prefix.S["phantom"] == 0
    a.release_request(5)
    a.release_request(6)
    idle(a, pg)


def test_a_holder_pair_without_an_idle_lane_falls_back_cold_and_says_so():
    a, model, drv, pg = make()
    A = prompt(14, 1000)
    prime(a, A, 4)  # chain on pair 1
    for slot in (4, 5, 6, 7):  # every lane of pair 1 is busy (live requests)
        call(a, [prompt(20 + slot, 300)], slots=[slot])
    start = sched_start(a, A)
    assert start == 768
    drv.ran.clear()
    assert first(call(a, [A], starts=[start], slots=[0])) == [cold_first(A)]
    assert pair_of(a, 0) == 0 and drv.ran[0] == (0, 256)  # nowhere to go: cold on the slot's pair
    assert a.prefix.S["phantom"] == 768 and a.prefix.S["wrong_pair"] > 0
    assert a._tags.keys() >= {4, 5, 6, 7}  # the live requests were not touched
    for slot in range(8):
        if a.lanes.lane[slot] in a._tags:
            a.release_request(slot)
    idle(a, pg)


def test_a_live_lane_is_never_taken_and_the_lowest_idle_lane_is_used():
    a, model, drv, pg = make()
    A = prompt(15, 1000)
    prime(a, A, 4)
    call(a, [prompt(30, 300)], slots=[4])  # lane 4 is LIVE (pair 1)
    start = sched_start(a, A)
    call(a, [A], starts=[start], slots=[0])
    assert (
        a.lanes.lane[0] == 5 and a.lanes.lane[4] == 4
    )  # lane 5 (idle), not the live lane 4; slot 4 keeps its live state's lane
    assert a.prefix.S["phantom"] == 0
    a.release_request(0)
    a.release_request(4)
    idle(a, pg)


def test_rows_of_one_call_never_take_each_others_lanes():
    a, model, drv, pg = make()
    A, B = prompt(16, 1000), prompt(17, 1000)
    prime(a, A, 4)
    prime(a, B, 5)  # two chains on pair 1
    sa, sb = sched_start(a, A), sched_start(a, B)
    # row 0 (slot 0, wants pair 1), row 1 (slot 4: already a lane of pair 1, start 0: keeps it), row 2 (slot 1, wants pair 1)
    C = prompt(18, 300)
    out = call(a, [A, C, B], starts=[sa, 0, sb], slots=[0, 4, 1])
    assert first(out) == [cold_first(A), cold_first(C), cold_first(B)]
    lanes = [a.lanes.lane[s] for s in (0, 4, 1)]
    assert (
        len(set(lanes)) == 3 and all(l // 4 == 1 for l in lanes) and a.lanes.lane[4] == 4
    )  # distinct, all on pair 1, the start-0 row kept ITS lane
    assert a.prefix.S["phantom"] == 0
    for s in (0, 4, 1):
        a.release_request(s)
    idle(a, pg)


def test_a_slot_whose_pair_has_no_pages_is_moved_even_without_a_hit():
    a, model, drv, pg = make(pages=reserved_pages(t.POOL_USERS) + 40)  # one lane's whole context per pair
    call(a, [prompt(40, 700)], slots=[0])  # pair 0's pages are taken
    out = call(a, [prompt(41, 700)], slots=[1])  # slot 1 = lane 1 = pair 0 would be PoolFull (a 4xx before routing)
    assert first(out) == [cold_first(prompt(41, 700))] and pair_of(a, 1) == 1
    a.release_request(0)
    a.release_request(1)
    idle(a, pg)


def test_no_pair_can_take_it_is_still_the_request_error_of_today(expect_error):
    a, model, drv, pg = make(pages=reserved_pages(t.POOL_USERS) + 40)
    call(a, [prompt(42, 700)], slots=[0])
    call(a, [prompt(43, 700)], slots=[4])  # both pairs hold one live lane
    with expect_error(t.ad.Qwen4RequestError, "no KV pages"):
        call(a, [prompt(44, 700)], slots=[1])
    assert a.lanes.lane == list(range(8))  # nothing was relabelled for a refused row
    a.release_request(0)
    a.release_request(4)
    idle(a, pg)


def test_streams_stay_exact_with_routing_across_both_pairs_under_churn():
    rng = random.Random(9)
    a, model, drv, pg = make()
    sim, done, jobs = t.HitSim(a), [], []
    sysp = [prompt(50 + i, 700) for i in range(3)]
    for i in range(40):
        jobs.append((rng.choice(sysp) + prompt(100 + i, rng.randrange(1, 400)), rng.randrange(8, 40)))
    while jobs or sim.reqs:
        while jobs and len(sim.reqs) < 8 and rng.random() < 0.5:
            p, n = jobs.pop()
            done.append((sim.prefill(p, n), p))
        if sim.reqs:
            sim.step(shuffle=(lambda rs: rng.sample(rs, len(rs))) if rng.random() < 0.4 else None)
    for r, p in done:
        assert r.out == fk.chain(p, r.max_new)
    S = a.prefix.S
    assert S["hit"] > 0 and S["requests"] == 40
    idle(a, pg)
    np.testing.assert_array_equal(sorted(a.lanes.lane), np.arange(8))


def test_the_old_lane_of_a_re_prefilled_slot_is_released_when_the_row_moves_pairs():
    a, model, drv, pg = make()
    A, X = prompt(60, 1000), prompt(61, 400)
    prime(a, A, 4)
    call(
        a, [X], slots=[0]
    )  # slot 0 is bound to a request the plugin now re-prefills (preempted / resumed) without a release_request
    assert 0 in a._tags
    call(a, [A], starts=[sched_start(a, A)], slots=[0])
    assert (
        pair_of(a, 0) == 1 and 0 not in a._tags and not pg.pools[0].mapped[0]
    )  # the stale binding and its pages went with the move
    assert a.prefix.S["phantom"] == 0
    a.release_request(0)
    idle(a, pg)


def test_when_one_idle_lane_is_left_the_longest_ask_gets_it():
    a, model, drv, pg = make()
    A, B = prompt(62, 1000), prompt(63, 700)
    prime(a, A, 4)
    prime(a, B, 5)  # both chains on pair 1
    for slot in (4, 5, 6):
        call(a, [prompt(70 + slot, 300)], slots=[slot])  # three live lanes on pair 1: one idle lane (7)
    sa, sb = sched_start(a, A), sched_start(a, B)
    assert sa > sb > 0
    out = call(a, [B, A], starts=[sb, sa], slots=[0, 1])  # the smaller ask is row 0
    assert first(out) == [cold_first(B), cold_first(A)]
    assert (
        pair_of(a, 1) == 1 and pair_of(a, 0) == 0
    )  # the longer ask (row 1) took lane 7; the other stays cold on pair 0
    assert a.prefix.S["hit"] == sa and a.prefix.S["phantom"] == sb
    for slot in range(8):
        if a.lanes.lane[slot] in a._tags:
            a.release_request(slot)
    idle(a, pg)
