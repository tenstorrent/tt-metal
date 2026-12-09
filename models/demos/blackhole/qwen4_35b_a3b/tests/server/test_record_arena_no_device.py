# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU (P3h-2): the tail-record arena bookkeeping and the record-position ladder (pure Python).

Pinned: where a prefill snapshots (grid points above the resume point, thinned by the ladder, the deepest always, the optional tip) and that every such position is a chunk end of the planner's plan; the slot life
(reserve / bind / cancel / drop, dedup keeps one copy); the victim order of b7's tip policy (checked at EVERY eviction of a seeded replay against an independent tier computation); pinned records never leave, a full
arena of pinned records skips instead of failing.  ``mutants_p3h_arena_v1.py`` breaks each rule once and this file must fail."""

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.driver import plan_chunks
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.record_arena import LADDER, RecordArena, record_positions

G = 4096


# ---------------------------------------------------------------------------------------------------------------------- positions
@pytest.mark.parametrize(
    "n, start, tip, want",
    [
        (10000, 0, False, [4096, 8192]),
        (10000, 0, True, [4096, 8192, 9984]),  # tip = the last full page (78 * 128), off the grid
        (10000, 4096, False, [8192]),
        (10000, 8192, False, []),  # nothing above the resume point
        (10000, 9984, True, []),  # the tip is not above a resume at the tip
        (4095, 0, False, []),  # below the first grid point: no record (the last full page is 3968)
        (4096, 0, False, [4096]),  # the record at n itself: a longer prompt resumes from it
        (8192 + 5, 0, True, [4096, 8192]),  # the last full page IS a grid point: no duplicate tip
        (65536, 0, False, [G * m for m in range(1, 17)]),  # n > 65536 starts the ladder, n == 65536 does not
        (65537, 0, False, [16384, 32768, 49152, 65536]),  # every 4th grid point (the deepest, 16, is one of them)
        (
            70000,
            0,
            False,
            [16384, 32768, 49152, 65536, 69632],
        ),  # + the deepest grid point (17) which is not a multiple of 4
        (70000, 32768, False, [49152, 65536, 69632]),
        (300000, 0, False, [G * m for m in (16, 32, 48, 64, 73)]),  # n > 262144: every 16th
        (300000, 0, True, [G * m for m in (16, 32, 48, 64, 73)] + [299904]),
    ],
)
def test_record_positions_cases(n, start, tip, want):
    assert record_positions(n, start, G, LADDER, tip) == want


def test_record_positions_are_chunk_ends_of_the_plan_and_above_the_resume_point():
    rng = np.random.default_rng(1)
    for _ in range(300):
        n = int(rng.integers(1, 40000))
        start = int(rng.integers(0, n)) // PAGE * PAGE if rng.random() < 0.7 else 0
        pos = record_positions(n, start, G, ladder=(), tip=False)
        assert pos == sorted(set(pos)) and all(start < p <= n and p % G == 0 for p in pos)
        ends = {c.end for c in plan_chunks(n, 4096, slot_rows=60000, start=start)}
        assert set(pos) <= ends, (n, start)
        P = n // PAGE
        tp = record_positions(n, start, G, ladder=(), tip=True)
        if tp != pos:  # a tip: the last full page, off the grid, reachable with a split
            assert tp[-1] == P * PAGE and P * PAGE % G and P * PAGE > start
            assert P * PAGE in {
                c.end
                for c in plan_chunks(n, 4096, slot_rows=60000, start=start, splits=(P * PAGE,), allow_pad_mid=True)
            }


# ---------------------------------------------------------------------------------------------------------------------- slots
def fill(a, keys):
    for k in keys:
        s = a.reserve()
        assert s is not None
        assert a.bind(s, k) == s


def test_slot_life_and_dedup_and_lru():
    dropped = []
    a = RecordArena(4, on_drop=dropped.append)
    s0 = a.reserve()
    assert s0 == 0 and a.pending == {0} and len(a) == 0
    assert a.bind(s0, "A") == 0 and a.slot_of("A") == 0
    fill(a, ["B", "C"])
    s = a.reserve()
    assert (
        a.bind(s, "A") == 0
    )  # the key already has its record: one copy, the new slot is back, A is the freshest again
    assert a.free == [3] and not a.pending and list(a.bound) == ["B", "C", "A"]
    s = a.reserve()
    a.cancel(s)  # an aborted prefill gives its slot back
    assert a.free == [3] and not a.pending
    fill(a, ["D"])
    assert not a.free and list(a.bound) == ["B", "C", "A", "D"]
    a.bind(a.reserve(), "E")
    assert dropped == ["B"] and list(a.bound) == ["C", "A", "D", "E"]  # the oldest went (not A: the dedup refreshed it)
    a.touch("C")
    a.bind(a.reserve(), "F")
    assert dropped == ["B", "A"]  # C was touched
    a.pin("D")
    a.unpin("D")  # a pin refreshes the record too (a request restored from it)
    a.bind(a.reserve(), "G")
    assert dropped == ["B", "A", "E"] and a.slot_of("D") is not None
    a.check()


def test_victim_tiers_then_skip_when_everything_is_pinned(expect_error):
    dropped = []
    a = RecordArena(4, on_drop=dropped.append)
    fill(a, ["prot", "cur", "other", "pinned"])  # LRU order: prot is the oldest
    a.protect("prot")
    a.pin("pinned")
    a.bind(
        a.reserve(cur={"cur"}), "n1"
    )  # tier 1 = not pinned, not protected, not of the current lineage: "other", although prot and cur are older
    assert dropped == ["other"]
    a.bind(
        a.reserve(cur={"cur"}), "n2"
    )  # tier 1 again: the record that was just written is the freshest one but it is tier 1 (cur does not name it)
    assert dropped == ["other", "n1"]
    a.bind(
        a.reserve(cur={"cur", "n2"}), "n3"
    )  # tier 1 is empty (cur, n2: current lineage; prot: protected; pinned): tier 2 = the oldest unprotected, the current lineage's older record
    assert dropped == ["other", "n1", "cur"]
    a.bind(a.reserve(cur={"n2", "n3"}), "n4")
    assert dropped[-1] == "n2"  # still tier 2, oldest first
    a.protect("n3")
    a.protect("n4")  # now every unpinned record is protected: tier 3 = the oldest of them
    a.bind(a.reserve(), "n5")
    assert (
        dropped[-1] == "prot" and "pinned" not in dropped and "prot" not in a.prot
    )  # a dropped record loses its protection
    a.pin("n3")
    a.pin("n4")
    a.pin("n5")
    assert a.reserve() is None and a.skipped == 1  # everything is pinned: the record is skipped, nothing changes
    assert sorted(a.bound) == ["n3", "n4", "n5", "pinned"] and not a.pending and len(dropped) == 5
    a.check()
    with expect_error(RuntimeError, "pinned"):
        a.drop("n5")
    a.unpin("n5")
    a.drop("n5")
    with expect_error(RuntimeError, "not pinned"):
        a.unpin("n5")


def test_protect_moves_with_the_lineage_and_dies_with_the_record(expect_error):
    a = RecordArena(3)
    fill(a, ["t0", "t1", "x"])
    a.protect("t0")
    a.protect("t1", replacing="t0")  # the next request of the stream resumed from t0 and wrote t1
    assert a.prot == {"t1"}
    a.drop("t1")
    assert a.prot == set()
    with expect_error(KeyError, "gone"):
        a.protect("gone")
    with expect_error(KeyError, "gone"):
        a.pin("gone")
    a.check()


# ---------------------------------------------------------------------------------------------------------------------- replay
@pytest.mark.parametrize("seed", range(6))
def test_random_replay_every_eviction_is_the_oldest_of_the_best_tier(seed):
    rng = np.random.default_rng(seed)
    K = 7
    a = RecordArena(K)
    log, stats = [], dict(evict=0, skip=0, dedup=0)
    state = {}

    def on_drop(key):
        # tier computed independently from the arena's own tables at the moment of the eviction
        cur, prot = state["cur"], state["prot"]
        tier = lambda k: 0 if (k not in cur and k not in prot) else (1 if k not in prot else 2)
        cand = [
            k for k in state["order"] if k not in state["pins"]
        ]  # LRU order, protections and pins as they were when the reserve started
        assert key in cand
        best = min(tier(k) for k in cand)
        assert (
            tier(key) == best and next(k for k in cand if tier(k) == best) == key
        ), "not the oldest record of the best tier"
        log.append(key)

    a.on_drop = on_drop
    state.update(cur=set(), order=[], prot=set(), pins=set())
    n = 0
    for _ in range(600):
        op = rng.random()
        keys = list(a.bound)
        state.update(order=list(a.bound), prot=set(a.prot), pins=set(a.pins))  # the tables as they are right now
        if op < 0.40:
            cur = {k for k in keys if rng.random() < 0.3}
            state["cur"] = cur
            before = a.evicted
            s = a.reserve(cur)
            if s is None:
                stats["skip"] += 1
            else:
                stats["evict"] += a.evicted - before
                key = f"k{n}" if rng.random() > 0.15 or not keys else keys[int(rng.integers(len(keys)))]
                n += 1
                stats["dedup"] += key in a.bound
                a.bind(s, key) if rng.random() > 0.1 else a.cancel(s)
        elif op < 0.48 and keys:
            a.pin(keys[int(rng.integers(len(keys)))])
        elif op < 0.55 and a.pins:
            a.unpin(list(a.pins)[int(rng.integers(len(a.pins)))])
        elif op < 0.60:  # every record in use: the next reserve must skip
            for k in keys:
                a.pin(k)
        elif op < 0.68:
            for k in list(a.pins):
                while a.pins[k]:
                    a.unpin(k)
        elif op < 0.80 and keys:
            a.protect(keys[int(rng.integers(len(keys)))], replacing=keys[int(rng.integers(len(keys)))])
        elif op < 0.88 and keys:
            a.touch(keys[int(rng.integers(len(keys)))])
        else:
            free_keys = [k for k in keys if k not in a.pins]
            if free_keys:
                k = free_keys[int(rng.integers(len(free_keys)))]
                a.on_drop = None  # an explicit drop (node eviction) is not a victim choice
                a.drop(k)
                a.on_drop = on_drop
        a.check()
    assert stats["evict"] > 40 and stats["skip"] > 0 and stats["dedup"] > 5, stats
