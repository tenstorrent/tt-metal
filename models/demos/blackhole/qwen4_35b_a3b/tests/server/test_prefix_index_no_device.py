# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU (P3h-1): the reference-counted pair pool and the content-keyed page index (pure Python).

What is pinned: chain keys (prefix property, salt, partial page); the shared pool is the P1 pool bit for bit when nothing is shared; a hit maps the SAME page ids into the new lane (no copy) and a page is freed only
when no lane maps it and the index does not hold it; reservations are all or nothing (a refused one evicts nothing, the hit chain is never evicted for its own request); eviction is leaf first, least recently used
first (brute-force oracle at every single removal); keep-existing insert; and a seeded random replay that audits the books AND the page contents after every event: a lane / a node never points at a page whose
bytes (here: the key of the prompt page written into it) were overwritten by someone else.  ``mutants_p3h_v1.py`` breaks each rule once and this file must fail."""

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PairPool, PoolFull
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.prefix_index import PrefixIndex, page_keys
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.shared_pool import SharedPairPool

SALT = b"w0"
RES = 2  # scratch + zero (the lane-count draft pages do not matter to the bookkeeping)


def prompt(values, tail=0):
    """One 128-token page per value (page content = that value) + ``tail`` trailing tokens (a partial last page)."""
    return np.concatenate([np.full(PAGE, v, dtype=np.int64) for v in values] + [np.full(tail, 99, dtype=np.int64)])


class Checked(PrefixIndex):
    """The index with a brute-force oracle at every removal: the victim is an unreferenced leaf with the smallest ``last_use`` of all of them."""

    removed = 0

    def _remove(self, n):
        eligible = [m for m in self.nodes.values() if m.children == 0 and self.pool.lane_refs[m.page] == 0]
        assert n in eligible, "evicted a node that is mapped by a lane or has a child"
        assert n.last_use == min(
            m.last_use for m in eligible
        ), "evicted a node that is not the least recently used leaf"
        Checked.removed += 1
        super()._remove(n)


class Sim:
    """A pair pool + index + a toy KV: ``content[page]`` = the chain key of the prompt page that was written into it (prefill writes the pages a lane allocates fresh; a hit writes nothing)."""

    def __init__(self, n_pages=24, lanes=4, max_pages=10, index_cls=Checked):
        self.pool = SharedPairPool(n_pages, lanes, max_pages, RES)
        self.idx = index_cls(self.pool)
        self.content, self.lane = {}, {}  # page -> key ; lane -> dict(keys, hit, done)

    def start(self, lane, toks, extra=0):
        keys = page_keys(toks, SALT)
        hit = self.idx.match(keys)
        new = self.pool.reserve_shared(lane, [h.page for h in hit], len(toks) + extra)  # PoolFull propagates
        self.idx.touch(hit)
        for j, p in enumerate(new, start=len(hit)):
            self.content[p] = keys[j] if j < len(keys) else None
        self.lane[lane] = dict(keys=keys, hit=len(hit), done=False)
        return len(hit)

    def finish(self, lane, lo=0):
        st = self.lane[lane]
        pages = self.pool.table[lane, : self.pool.mapped[lane]].tolist()
        new = self.idx.insert(st["keys"], pages, lo, len(st["keys"]))
        st["done"] = True
        return new

    def release(self, lane):
        self.pool.release(lane)
        del self.lane[lane]

    def audit(self):
        self.idx.check()
        for lane, st in self.lane.items():
            for j, k in enumerate(st["keys"]):
                assert self.content[int(self.pool.table[lane, j])] == k, f"lane {lane} page {j} was overwritten"
        for n in self.idx.nodes.values():
            assert self.content[n.page] == n.key, "an index node points at a page that was overwritten"


# ---------------------------------------------------------------------------------------------------------------------- keys
def test_keys_are_chained_salted_and_only_for_full_pages():
    a = page_keys(prompt([1, 2, 3], tail=40), SALT)
    assert (
        len(a) == 3
        and len(page_keys(prompt([1, 2, 3], tail=127), SALT)) == 3
        and len(page_keys(prompt([], tail=127), SALT)) == 0
    )
    assert page_keys(prompt([1, 2, 3, 4]), SALT)[:3] == a  # a key fixes the whole prefix, the tail does not matter
    b = page_keys(prompt([1, 9, 3]), SALT)
    assert (
        a[0] == b[0] and a[1] != b[1] and a[2] != b[2]
    )  # one token differing in page 1 changes keys 1.. and not key 0
    t = prompt([1, 2, 3]).copy()
    t[2 * PAGE + 5] += 1
    c = page_keys(t, SALT)
    assert c[:2] == a[:2] and c[2] != a[2]
    assert not set(page_keys(prompt([1, 2, 3]), b"w1")) & set(
        a
    )  # a different checkpoint / KV format never meets these keys
    assert not set(page_keys(prompt([1, 2, 3]), SALT + b"x" * 80)) & set(
        page_keys(prompt([1, 2, 3]), SALT + b"x" * 81)
    )  # a long salt is hashed, not truncated
    assert (
        page_keys(prompt([5, 5]), SALT)[0] != page_keys(prompt([5, 5]), SALT)[1]
    )  # the same page content at another depth is another key


# ---------------------------------------------------------------------------------------------------------------------- the pool
def test_without_sharing_the_pool_is_the_p1_pool_bit_for_bit():
    rng = np.random.default_rng(3)
    a, b = PairPool(30, 4, 9, RES), SharedPairPool(30, 4, 9, RES)
    for _ in range(400):
        lane, n = int(rng.integers(4)), int(rng.integers(1, 9 * PAGE + 1))
        if rng.random() < 0.6:
            ra = rb = "full"
            try:
                ra = a.reserve(lane, n)
            except PoolFull:
                pass
            try:
                rb = b.reserve(lane, n)
            except PoolFull:
                pass
            assert ra == rb
        else:
            assert a.release(lane) == b.release(lane)
        assert (a.table == b.table).all() and a.free == b.free and a.mapped == b.mapped
        b.check()


def test_from_table_counts_the_lane_references():
    table = np.arange(RES, RES + 8, dtype=np.int32).reshape(2, 4)
    p = SharedPairPool.from_table(table, RES + 8, RES)
    p.check()
    assert p.lane_refs[RES:].tolist() == [1] * 8 and not p.lane_refs[:RES].any() and p.free == []
    assert p.release(0) == [2, 3, 4, 5] and p.free == [5, 4, 3, 2] and p.lane_refs[RES : RES + 4].sum() == 0
    p.check()


def test_hold_and_drop_rules(expect_error):
    p = SharedPairPool(8, 2, 4, RES)
    p.reserve(0, 2 * PAGE)
    with expect_error(ValueError, "not a data page"):
        p.hold(1)
    with expect_error(ValueError, "mapped by no lane"):
        p.hold(5)
    p.hold(2)
    with expect_error(ValueError, "already held"):
        p.hold(2)
    assert p.drop(2) is False and 2 not in p.free and not p.held[2]  # the lane still maps it: let go of, not freed
    p.hold(2)
    assert (
        p.release(0) == [2, 3] and p.free == [7, 6, 5, 4, 3] and p.held[2]
    )  # page 3 freed, page 2 stays (held, unreferenced)
    assert p.drop(2) is True and p.free[-1] == 2 and not p.held[2]
    with expect_error(ValueError, "not held"):
        p.drop(2)
    p.check()


def test_a_hit_maps_the_same_page_ids_and_a_page_is_freed_at_the_last_reference_and_unheld(expect_error):
    s = Sim()
    toks = prompt([1, 2, 3], tail=40)
    assert s.start(0, toks, extra=100) == 0  # cold: n = 3 * 128 + 40 + 100 = 524 tokens -> 5 pages
    assert len(s.finish(0)) == 3 and len(s.idx) == 3 and s.pool.mapped[0] == 5  # only the 3 FULL pages are indexed
    shared = s.pool.table[0, :3].tolist()
    assert s.start(1, toks, extra=100) == 3
    assert s.pool.table[1, :3].tolist() == shared  # no copy: the same ids
    assert s.pool.table[1, 3] != s.pool.table[0, 3]  # the partial tail page is the lane's own
    assert s.pool.lane_refs[shared].tolist() == [2, 2, 2] and s.idx.evictable == 0
    s.audit()
    s.release(0)
    assert s.pool.lane_refs[shared].tolist() == [1, 1, 1] and s.idx.evictable == 0 and s.pool.held[shared].all()
    s.release(1)
    assert s.pool.lane_refs[shared].tolist() == [0, 0, 0] and s.idx.evictable == 3
    assert s.pool.free_pages == 24 - RES - 3  # the 3 cached pages stay out of the free list, the 2 tail pages are back
    assert [
        n.page for n in s.idx.match(page_keys(toks, SALT))
    ] == shared  # pure: still resident, nothing counted or pinned
    assert s.pool.lane_refs[shared].sum() == 0
    assert (
        s.idx.match([b"x" * 16] + page_keys(toks, SALT)) == []
    )  # the match is a PREFIX: it stops at the first key that is not resident
    s.audit()
    with expect_error(RuntimeError, "no lane reference"):
        s.pool._unref([shared[0]])


def test_reserve_shared_refuses_bad_input_and_a_lane_that_already_maps(expect_error):
    s = Sim()
    s.start(0, prompt([1, 2]), extra=0)
    s.finish(0)
    pg = s.pool.table[0, :2].tolist()
    with expect_error(ValueError, "already maps"):
        s.pool.reserve_shared(0, pg, 3 * PAGE)
    with expect_error(ValueError, "not cached data pages"):
        s.pool.reserve_shared(1, [pg[0], 20], 3 * PAGE)  # page 20 is not held
    with expect_error(ValueError, "shared pages"):
        s.pool.reserve_shared(1, pg + pg, 4 * PAGE)
    with expect_error(ValueError, "shared pages"):
        s.pool.reserve_shared(1, pg, PAGE)  # more shared pages than the request has
    assert s.pool.mapped[1] == 0 and s.pool.lane_refs[pg].tolist() == [1, 1]
    s.audit()


def snapshot(s):
    p = s.pool
    return (
        p.table.copy(),
        list(p.mapped),
        list(p.free),
        p.lane_refs.copy(),
        p.held.copy(),
        sorted(s.idx.nodes),
        s.idx.evictable,
    )


def same(a, b):
    return all((x == y).all() if isinstance(x, np.ndarray) else x == y for x, y in zip(a, b))


def test_a_refused_reservation_changes_nothing_and_evicts_nothing(expect_error):
    s = Sim(n_pages=RES + 8, lanes=3, max_pages=12)  # 8 data pages
    s.start(0, prompt([1, 2, 3, 4]))
    s.finish(0)
    s.release(0)  # 4 cached pages, unreferenced; 4 free
    s.start(1, prompt([7, 8]), extra=0)  # 2 free pages used; 2 free left, 4 evictable
    s.finish(1)
    before = snapshot(s)
    with expect_error(PoolFull, "more pages needed"):
        s.pool.reserve(2, 10 * PAGE)  # 10 > 2 free + 4 evictable: refused, and nothing may have been evicted for it
    assert same(snapshot(s), before)
    s.audit()
    # the hit chain is referenced before the eviction runs, so it is never evicted to make room for its own request
    s.release(1)
    toks = prompt([1, 2, 3, 4])
    before = snapshot(s)
    with expect_error(PoolFull, "more pages needed"):
        s.start(
            2, toks, extra=7 * PAGE
        )  # 4 hit pages + 7 more > 8 data pages: 2 free + 2 evictable (the 7-8 chain; the hit chain is referenced) < 7, refused, nothing evicted
    assert same(snapshot(s), before)
    s.audit()
    # and when it does fit, the other chain is what goes
    assert s.start(2, toks, extra=4 * PAGE) == 4  # 4 more pages = 2 free + the 2 pages of the 7-8 chain
    assert [n.key for n in s.idx.match(page_keys(toks, SALT))] == page_keys(toks, SALT)
    assert s.idx.match(page_keys(prompt([7, 8]), SALT)) == []
    s.audit()


def test_reserve_grows_a_lane_by_evicting_unreferenced_leaves():
    s = Sim(n_pages=RES + 6, lanes=2, max_pages=8)
    s.start(0, prompt([1, 2, 3]))
    s.finish(0)
    s.release(0)  # 3 cached, 3 free
    s.start(1, prompt([4]), extra=0)
    assert s.pool.reserve(1, 4 * PAGE) and s.idx.evicted == 1  # 3 more pages wanted, 2 free: one leaf evicted
    assert len(s.idx.match(page_keys(prompt([1, 2, 3]), SALT))) == 2  # the chain lost its TAIL only
    s.audit()


def test_eviction_is_leaf_first_lru_and_touch_refreshes():
    s = Sim()
    p1, p2 = prompt([1, 2, 3]), prompt([1, 4])
    s.start(0, p1)
    s.finish(0)
    s.release(0)
    s.start(0, p2)
    s.finish(0)
    s.release(0)  # P1's chain 1-2-3 released first (oldest), P2's leaf 1-4 later
    k1, k2 = page_keys(p1, SALT), page_keys(p2, SALT)
    s.idx.touch(s.idx.match(k1))  # P1 is used again: now P2's leaf is the oldest
    assert s.idx.evict(1) == 1
    assert (
        len(s.idx.match(k1)) == 3 and len(s.idx.match(k2)) == 1
    )  # the 1-4 leaf went, the shared root and P1's chain stayed
    assert (
        s.idx.evict(1) == 1 and len(s.idx.match(k1)) == 2
    )  # next: P1's TAIL (a middle node is never evicted before its leaf), root 1 still has a child
    assert s.idx.evict(10) == 2 and len(s.idx) == 0 and s.pool.free_pages == 24 - RES
    s.audit()


def test_a_referenced_page_is_never_evicted():
    s = Sim()
    s.start(0, prompt([1, 2, 3]))
    s.finish(0)
    assert s.idx.evict(10) == 0 and len(s.idx) == 3 and s.idx.evictable == 0
    s.release(0)
    assert s.idx.evictable == 3 and s.idx.evict(2) == 2 and len(s.idx) == 1
    s.audit()
    s.start(1, prompt([1, 2, 3]))
    s.finish(1)
    s.release(1)
    pages = [n.page for n in s.idx.match(page_keys(prompt([1, 2, 3]), SALT))]
    s.pool.reserve_shared(
        0, pages, 3 * PAGE
    )  # a hit that forgot to touch: the heap entries are still valid, the lane reference alone protects the pages
    assert s.idx.evict(10) == 0 and len(s.idx) == 3
    s.pool.release(0)
    s.audit()


def test_a_chain_extended_under_an_unreferenced_parent_keeps_the_parent():
    s = Sim()
    s.start(0, prompt([1, 2, 3, 4]))  # cold, still prefilling
    s.start(1, prompt([1, 2]))
    s.finish(1)
    s.release(1)  # nodes 1-2 cached, unreferenced, the leaf is in the eviction heap
    new = s.finish(0)  # the long chain now hangs 3-4 under node 2 (lane 1's page), mapped by lane 0 alone
    assert len(new) == 2 and s.idx.nodes[page_keys(prompt([1, 2]), SALT)[1]].children == 1
    assert (
        s.idx.evict(10) == 0 and len(s.idx) == 4
    )  # the parent has a (referenced) child now: it is not a leaf any more
    s.audit()
    s.release(0)
    assert s.idx.evict(10) == 4
    s.audit()


def test_the_lru_clock_is_the_moment_a_page_becomes_evictable():
    s = Sim()
    s.start(0, prompt([1, 2]))
    s.start(1, prompt([3, 4]))
    s.finish(0)
    s.finish(1)  # inserted: chain 1-2 first, chain 3-4 second
    s.release(1)
    s.release(0)  # but chain 3-4 is released first: it was last used first
    assert s.idx.evict(1) == 1
    assert (
        len(s.idx.match(page_keys(prompt([3, 4]), SALT))) == 1
        and len(s.idx.match(page_keys(prompt([1, 2]), SALT))) == 2
    )
    s.audit()


def test_insert_keeps_the_existing_node_and_a_raced_longer_chain_hangs_under_it():
    s = Sim()
    short, long_ = prompt([1, 2]), prompt([1, 2, 3, 4])
    s.start(0, long_)  # both cold at the same time (neither sees the other's pages)
    s.start(1, short)
    assert len(s.finish(1)) == 2  # the short one finishes first
    first = [n.page for n in s.idx.match(page_keys(short, SALT))]
    assert [n.key for n in s.finish(0)] == page_keys(long_, SALT)[
        2:
    ]  # keys 0, 1 kept (lane 1's pages), only 2, 3 are new (lane 0's pages)
    assert [n.page for n in s.idx.match(page_keys(long_, SALT))][:2] == first
    assert s.pool.table[0, :2].tolist() != first
    s.audit()
    s.release(
        1
    )  # the parents are now unreferenced but have a referenced child: nothing is evictable yet that is not a leaf
    assert s.idx.evict(10) == 0 and len(s.idx) == 4
    s.audit()
    s.release(0)
    assert s.idx.evictable == 4 and s.idx.evict(10) == 4 and s.pool.free_pages == 24 - RES
    s.audit()


def test_a_node_moves_to_the_lane_that_recomputed_its_page_when_nobody_maps_the_old_one():
    """B-2: a truncated chain that is rebuilt (or a twin that finished first): the lane's tail hangs under pages the LANE maps, the old pages go back to the pool."""
    s = Sim()
    full = prompt([1, 2, 3, 4])
    s.start(0, full)
    s.finish(0)
    s.release(0)  # cached, unreferenced
    assert s.idx.evict(1) == 1 and len(s.idx) == 3  # the leaf is gone: the chain is truncated at 3 pages
    old = [n.page for n in s.idx.match(page_keys(full, SALT))]
    s.pool.reserve(1, len(full))  # a lane that computed the whole prompt itself (the resume was below the chain's end)
    keys = page_keys(full, SALT)
    pages = s.pool.table[1, :4].tolist()
    for j, p in enumerate(pages):
        s.content[p] = keys[j]
    s.lane[1] = dict(keys=keys, hit=0, done=False)
    free0 = len(s.pool.free)
    new = s.idx.insert(keys, pages, 0, 4)
    assert [n.key for n in new] == keys[3:] and [
        s.idx.nodes[k].page for k in keys
    ] == pages  # the whole chain is on the lane's pages
    assert s.idx.adopted == 3 and all(p in s.pool.free for p in old) and len(s.pool.free) == free0 + 3
    assert s.idx.nodes[keys[3]].parent == keys[2] and s.idx.nodes[keys[2]].children == 1
    s.audit()
    assert s.idx.evictable == 0  # the lane maps all of it
    s.release(1)
    assert s.idx.evictable == 4 and s.idx.evict(10) == 4
    s.audit()


def test_a_page_another_lane_still_maps_is_not_taken_and_the_tail_under_it_is_stuck_until_that_lane_is_done():
    """B-2: two cold twins, the second one longer.  Its tail hangs under the first one's page; when the first lane is done its pages are unreferenced but NOT evictable (a referenced child sits under them): ``evictable`` says so."""
    s = Sim()
    short, long_ = prompt([1, 2]), prompt([1, 2, 3, 4])
    s.start(0, long_)
    s.start(1, short)  # both cold at once
    s.finish(1)
    new = s.finish(0)
    assert (
        s.idx.adopted == 0 and [n.key for n in new] == page_keys(long_, SALT)[2:]
    )  # lane 1's pages are mapped: no adoption, the tail hangs under them
    assert s.idx.evictable == 0
    s.release(1)
    assert (
        s.idx.n_unref == 2 and s.idx.evictable == 0 and s.pool.evictable() == 0
    )  # unreferenced, but stuck under lane 0's child
    s.audit()
    assert s.idx.evict(10) == 0
    s.release(0)
    assert s.idx.evictable == 4 and s.pool.evictable() == 4
    s.audit()


def test_the_evictable_count_is_exactly_what_eviction_frees_under_a_seeded_replay():
    import random

    for seed in range(40):
        rng = random.Random(seed)
        s = Sim(n_pages=RES + 30, lanes=4, max_pages=8)
        for _ in range(150):
            lane = rng.randrange(4)
            op = rng.choice(["start", "finish", "release", "evict"])
            if op == "start" and lane not in s.lane:
                try:
                    s.start(
                        lane,
                        prompt([rng.choice([1, 2]), rng.choice([3, 4]), rng.choice([5, 6, 7])][: rng.randint(1, 3)]),
                        extra=rng.choice([0, 130]),
                    )
                except PoolFull:
                    pass
            elif op == "finish" and lane in s.lane and not s.lane[lane]["done"]:
                s.finish(lane)
            elif op == "release" and lane in s.lane:
                s.release(lane)
            elif op == "evict":
                want = s.idx.evictable
                before = len(s.idx)
                assert (
                    s.idx.evict(10**6) == want and len(s.idx) == before - want
                )  # exact: evict everything that can go, the count said how many
            s.audit()


def test_insert_validates_its_arguments_and_the_parent_chain(expect_error):
    s = Sim()
    s.start(0, prompt([1, 2, 3]))
    keys = page_keys(prompt([1, 2, 3]), SALT)
    pages = s.pool.table[0, :3].tolist()
    with expect_error(ValueError, "insert"):
        s.idx.insert(keys, pages, 2, 4)
    with expect_error(ValueError, "no indexed parent"):
        s.idx.insert(keys, pages, 1, 3)
    assert len(s.idx) == 0
    s.idx.insert(keys, pages, 0, 3)
    s.audit()


def test_the_heap_stays_bounded_under_churn_and_the_rebuild_keeps_the_live_entries():
    s = Sim(n_pages=RES + 16, lanes=2, max_pages=6)
    keys = page_keys(prompt([1, 2, 3]), SALT)
    rebuilt = False
    for i in range(
        300
    ):  # one cached chain referenced / released / touched over and over: stale heap entries pile up until a push rebuilds the heap
        s.start(0, prompt([1, 2, 3]))
        if i == 0:
            s.finish(0)
        n0 = len(s.idx.heap)
        s.release(0)
        n1 = len(s.idx.heap)
        if n1 <= n0:  # the release's push rebuilt the heap: it holds exactly the live entries
            rebuilt = True
            break
        s.idx.touch(s.idx.match(keys))
        if len(s.idx.heap) <= n1:  # (or the touch's push did)
            rebuilt = True
            break
    assert rebuilt and len(s.idx.heap) <= 4 * len(s.idx) + 64
    s.audit()
    assert s.idx.evict(3) == 3  # all three come out, tail first (the oracle in Checked asserts the order)


# ---------------------------------------------------------------------------------------------------------------------- replay
@pytest.mark.parametrize("seed", range(8))
def test_random_replay_keeps_the_books_and_the_page_contents(seed):
    rng = np.random.default_rng(seed)
    s = Sim(n_pages=RES + 20, lanes=4, max_pages=10)
    stats = dict(full=0, hit=0, shared=0, evict=0)
    Checked.removed = 0
    for _ in range(500):
        op = rng.random()
        idle = [l for l in range(4) if l not in s.lane]
        busy = list(s.lane)
        if (
            op < 0.35 and idle
        ):  # a request: a few page values from a tiny alphabet so prefixes collide, a partial tail, some decode room
            vals = rng.integers(0, 3, int(rng.integers(0, 6))).tolist()
            toks = prompt(vals, tail=int(rng.integers(0, PAGE)))
            if len(toks):
                try:
                    stats["hit"] += s.start(idle[0], toks, extra=int(rng.integers(0, 2 * PAGE)))
                except PoolFull:
                    stats["full"] += 1
        elif op < 0.60 and busy:
            lane = int(rng.choice(busy))
            if not s.lane[lane]["done"]:
                s.finish(lane, lo=s.lane[lane]["hit"] if rng.random() < 0.5 else 0)
        elif op < 0.80 and busy:
            s.release(int(rng.choice(busy)))
        elif op < 0.88 and busy:  # decode growth
            lane = int(rng.choice(busy))
            try:
                s.pool.reserve(lane, int(s.pool.mapped[lane] * PAGE + rng.integers(1, 2 * PAGE)))
            except PoolFull:
                stats["full"] += 1
        elif op < 0.95:
            s.idx.evict(int(rng.integers(1, 4)))
        elif s.idx.nodes:
            keys = list(s.idx.nodes)
            s.idx.touch([s.idx.nodes[keys[int(rng.integers(len(keys)))]]])
        stats["shared"] += int((s.pool.lane_refs > 1).any())
        s.audit()
    for lane in list(s.lane):
        s.release(lane)
    s.audit()
    assert (
        s.idx.evictable == len(s.idx) and s.pool.free_pages + len(s.idx) == 20
    )  # every page is free or cached once the lanes are gone
    stats["evict"] = Checked.removed
    assert (
        stats["hit"] > 20 and stats["full"] > 0 and stats["shared"] > 20 and stats["evict"] > 10
    ), stats  # the replay really exercises hits, sharing, refusals and eviction


# ---------------------------------------------------------------------------------------------------------------------- PagedKV
def test_paged_kv_with_the_shared_pool_is_p1_and_reserve_shared_moves_the_versions():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv as pk

    a = pk.PagedKV(h=2, pool_users=4, ctx=4224, shuffle_seeds=(3, 4))
    b = pk.PagedKV(h=2, pool_users=4, ctx=4224, shuffle_seeds=(3, 4), pool_cls=SharedPairPool)
    for lane, n in ((0, 300), (1, 1000), (2, 500), (0, 900), (3, 2000)):
        assert a.reserve(lane, n) == b.reserve(lane, n)
    assert a.release(1) == b.release(1)
    for p in range(2):
        assert (a.pools[p].table == b.pools[p].table).all() and a.pools[p].free == b.pools[p].free
    assert (
        (a.version, a.epoch) == (b.version, b.epoch)
        and isinstance(b.pools[0], SharedPairPool)
        and type(a.pools[0]) is PairPool
    )
    idx = PrefixIndex(b.pools[0])
    pages = b.pools[0].table[0, :2].tolist()
    idx.insert(page_keys(prompt([1, 2]), SALT), pages, 0, 2)
    v, e = b.version, b.epoch
    assert (
        b.reserve_shared(1, pages, 2 * PAGE - pk.EXTRA) == [] and b.pools[0].table[1, :2].tolist() == pages
    )  # a full hit needs no fresh page, the table still changed
    assert b.version == v + 1 and b.epoch == e + 1
    b.release(1)
    assert (
        len(b.reserve_shared(1, pages, 2 * PAGE - pk.EXTRA + 1)) == 1
    )  # EXTRA rows for the MTP rows are reserved on a hit too
    b.pools[0].check()
