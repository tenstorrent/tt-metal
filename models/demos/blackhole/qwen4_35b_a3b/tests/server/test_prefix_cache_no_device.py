# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU (P3h-2b): the prefix cache orchestrator on a real ``PagedKV`` (shared pool) with a fake record store: lookup / begin / on_chunk / commit / abort, the honest-hit rules, the loss ledger.

Pinned: a warm prefill resumes at the deepest resident record and runs ONLY the cold plan's chunks from there; the record restored is the one of the resume position (the fake store's bytes carry their chain key);
``begin`` serves ``min(start_pos, own lookup)`` and counts / logs the difference (``phantom``); the last token is never skipped; the other DP pair's data is a miss (``wrong_pair``); a record is pinned from ``begin``
to ``commit`` / ``abort``; an aborted prefill changes nothing; pages above the highest record are never indexed; evicting a node drops its record and a lost record falls back to the next lower one; two concurrent cold
prefills of one prefix keep one record per key; the ledger identity holds on every request of a seeded replay that also audits the page and record contents.  ``mutants_p3h_v5.py`` breaks each rule once."""

import logging

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv as pk
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.driver import plan_chunks
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PoolFull
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.prefix_cache import PrefixCache
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.prefix_index import page_keys
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.shared_pool import SharedPairPool

SALT = b"w0"
CTX = 5 * 4096
G = 32  # pages per grid point


def toks(*segs, tail=0):
    """Token ids: a page per entry, ``(value, pages)`` runs, + ``tail`` trailing tokens."""
    return np.concatenate([np.full(PAGE * c, v, dtype=np.int64) for v, c in segs] + [np.full(tail, 7, dtype=np.int64)])


class Store:
    """The record bytes are the chain key of the page the record ends at: a restore of the wrong record (stale slot, other prefix) is visible."""

    def __init__(self):
        self.content, self.cur, self.restored, self.want = {}, {}, [], {}

    def snapshot(self, binding, slot):
        keys, end = self.cur[binding]
        self.content[slot] = keys[end // PAGE - 1]

    def restore(self, binding, slot):
        keys, start = self.want[binding]
        assert self.content[slot] == keys[start // PAGE - 1], "restored the record of another position / prefix"
        self.restored.append((binding, slot))


def make(arena=8, pages_per_pair=None, tip=False, **kw):
    kv = pk.PagedKV(h=2, pool_users=4, ctx=CTX, pages_per_pair=pages_per_pair, pool_cls=SharedPairPool)
    store = Store()
    return PrefixCache(kv, SALT, arena_slots=arena, store=store, tip=tip, **kw), store


def prefill(c, store, lane, t, start_pos=None, req="r", extra=64, fail_after=None):
    """What the driver does around the cache: begin, restore, the cold plan's chunks from ``h.start``, snapshot at record positions, commit (or abort + release)."""
    keys = page_keys(t, SALT)
    sp = c.confirm(t) if start_pos is None else start_pos
    h = c.begin(lane, t, sp, len(t) + extra, req=req)
    store.want[lane] = (keys, h.start)
    c.restore(h, lane)
    ran = []
    for ch in plan_chunks(len(t), 4096, slot_rows=CTX, start=h.start):
        ran.append((ch.start, ch.end))
        if fail_after is not None and len(ran) > fail_after:
            c.abort(h)
            c.kv.release(lane)
            return h, ran
        store.cur[lane] = (keys, ch.end)
        c.on_chunk(h, ch.end, lane)
    c.commit(h)
    return h, ran


def lane_pages(c, lane):
    pair, user = c.kv.where(lane)
    return c.kv.pools[pair].table[user, : c.kv.pools[pair].mapped[user]].tolist()


A = toks((1, 96), tail=50)  # n = 12338: records at 4096, 8192, 12288


# ---------------------------------------------------------------------------------------------------------------------- warm == cold plan tail
def test_cold_then_warm_resumes_at_the_deepest_record_and_runs_only_the_tail():
    c, st = make()
    h0, ran0 = prefill(c, st, 0, A, req="cold")
    assert (
        h0.start == 0
        and h0.positions == [4096, 8192, 12288]
        and ran0 == [(0, 4096), (4096, 8192), (8192, 12288), (12288, 12338)]
    )
    assert len(c.arena) == 3 and c.arena.prot == {(0, page_keys(A, SALT)[95])} and c.S["records_written"] == 3
    assert (
        h0.ledger["hit"] == 0 and h0.ledger["unseen"] == len(A) and h0.cache_slot is None
    )  # a cold request: everything is unseen
    cold_pages = lane_pages(c, 0)
    c.kv.release(0)
    c.check()
    assert c.confirm(A) == 12288
    h1, ran1 = prefill(c, st, 1, A, req="warm")
    assert h1.start == 12288 and ran1 == [(12288, 12338)] and h1.positions == []
    assert lane_pages(c, 1)[:96] == cold_pages[:96]  # the same page ids, no copy
    assert st.restored == [(1, h1.cache_slot)] and c.S["phantom"] == 0
    assert (
        h1.ledger["hit"] == 12288
        and h1.ledger["unseen"] == 50
        and sum(h1.ledger[k] for k in ("cap", "evict", "stride", "rec", "wrong_pair")) == 0
    )
    c.kv.release(1)
    c.check()
    assert c.kv.pools[0].lane_refs.sum() == 0 and c.arena.pins == {}


def test_an_extension_resumes_from_the_old_tip_and_writes_the_next_record():
    c, st = make()
    prefill(c, st, 0, A)
    c.kv.release(0)
    B = toks((1, 96), (2, 40), tail=10)  # n = 17418: the old prompt + 5080 tokens
    prev = set(c.arena.prot)
    h, ran = prefill(c, st, 0, B, req="turn2")
    assert h.start == 12288 and h.positions == [16384] and ran == [(12288, 16384), (16384, 17418)]
    kb = page_keys(B, SALT)
    assert c.arena.prot == {(0, kb[127])} and not (prev & c.arena.prot)  # the stream's protection moved to the new tip
    assert (
        c.idx[0].nodes[kb[127]].record is not None and len(c.idx[0]) == 128 and kb[128] not in c.idx[0].nodes
    )  # indexed up to the new record only
    c.kv.release(0)
    assert c.confirm(B) == 16384 and c.confirm(A) == 12288
    c.check()


def test_the_last_token_is_never_skipped_and_the_ledger_says_why():
    c, st = make()
    E = toks((1, 64))  # n = 8192: records at 4096 and 8192
    prefill(c, st, 0, E)
    c.kv.release(0)
    assert c.confirm(E) == 4096  # the record at 8192 would skip the last token
    h, ran = prefill(c, st, 0, E)
    assert h.start == 4096 and ran == [(4096, 8192)]
    L = h.ledger
    assert (L["hit"], L["cap"], L["stride"], L["rec"], L["unseen"], L["evict"]) == (
        4096,
        128,
        8064 - 4096,
        0,
        0,
        0,
    ) and sum(L[k] for k in ("hit", "unseen", "cap", "evict", "wrong_pair", "stride", "rec")) == 8192


def test_start_pos_caps_the_hit_and_zero_never_resumes():
    c, st = make()
    prefill(c, st, 0, A)
    c.kv.release(0)
    for sp, want in ((4096, 4096), (5000, 4096), (8191, 4096), (8192, 8192), (0, 0), (100, 0)):
        h = c.begin(0, A, sp, len(A) + 64)
        assert h.start == want, (sp, want)  # the deepest record at or below what the scheduler counted, never above it
        c.abort(h)
        c.kv.release(0)
    assert (
        c.S["phantom"] == (5000 - 4096) + (8191 - 4096) + 100
    )  # what was asked and not served is counted, whatever the reason
    c.check()


# ---------------------------------------------------------------------------------------------------------------------- honest hit
def test_a_lost_hit_between_confirm_and_begin_is_served_as_a_miss_and_counted(caplog):
    caplog.set_level(logging.INFO, logger="vllm.qwen4.prefix")
    c, st = make()
    prefill(c, st, 0, A)
    c.kv.release(0)
    asked = c.confirm(A)
    assert asked == 12288
    c.idx[0].evict(1000)  # memory pressure in the gap: every cached page (and with it every record) is gone
    assert len(c.arena) == 0 and len(c.idx[0]) == 0
    h = c.begin(0, A, asked, len(A) + 64, req="late")
    assert (
        h.start == 0 and c.S["phantom"] == 12288 and c.S["phantom_requests"] == 1
    )  # the model skips nothing, the counter says so
    assert any("APC phantom: req=late confirmed=12288 served=0" in r.getMessage() for r in caplog.records)
    assert h.ledger["evict"] == 12288 and h.ledger["unseen"] == 50
    c.abort(h)


def test_the_other_pairs_data_is_a_miss_and_a_wrong_pair_loss(caplog):
    caplog.set_level(logging.INFO, logger="vllm.qwen4.prefix")
    c, st = make()
    prefill(c, st, 0, A)  # pair 0
    c.kv.release(0)
    assert c.confirm(A) == 12288  # a prediction over both pairs
    h, ran = prefill(c, st, 2, A, start_pos=12288, req="x")  # lane 2 is pair 1
    assert h.pair == 1 and h.start == 0 and ran[0] == (0, 4096) and c.S["phantom"] == 12288
    c.kv.release(2)
    assert h.ledger["wrong_pair"] == 12288 and h.ledger["evict"] == 0
    assert any("reason=wrong_pair" in r.getMessage() for r in caplog.records)
    h, ran = prefill(c, st, 2, A)  # now pair 1 has its own copy, pair 0 keeps its
    c.kv.release(2)
    assert (
        h.start == 12288
        and h.pair == 1
        and len(c.idx[0].match(page_keys(A, SALT))) == 96 == len(c.idx[1].match(page_keys(A, SALT)))
    )
    c.idx[0].evict(1000)
    assert c.confirm(A) == 12288  # the prediction looks at both pairs: pair 1 still has it
    c.check()


# ---------------------------------------------------------------------------------------------------------------------- pins, abort, eviction
def test_a_record_in_use_is_pinned_until_commit_and_survives_arena_pressure():
    c, st = make(arena=3)
    prefill(c, st, 0, A)
    c.kv.release(0)
    B = toks((1, 96), (2, 40), tail=10)
    keys = page_keys(B, SALT)
    h = c.begin(1, B, c.confirm(B), len(B) + 64, req="b")
    assert h.start == 12288 and c.arena.pins == {h.hit.rkey: 1}
    D = toks((3, 96), tail=5)  # another prefix wants 3 records while the arena is full (A's three, one of them pinned)
    prefill(c, st, 0, D, req="d")
    assert h.hit.rkey in c.arena.bound and c.idx[0].nodes[h.hit.rkey[1]].record == h.cache_slot  # pinned: not taken
    assert (
        len(c.arena) == 3 and c.S["records_skipped"] == 1
    )  # D wrote 2 of its 3 records (A's two unpinned ones went), the third found nothing to evict and was skipped
    st.want[1] = (keys, h.start)
    c.restore(h, 1)  # the pinned slot still holds the record of position 12288
    c.commit(h)
    assert c.arena.pins == {}
    c.kv.release(0)
    c.kv.release(1)
    c.check()


def test_an_aborted_prefill_changes_nothing():
    c, st = make()
    prefill(c, st, 0, A)
    c.kv.release(0)
    B = toks((1, 96), (2, 40), tail=10)
    before = (sorted(c.idx[0].nodes), dict(c.arena.bound), set(c.arena.prot), list(c.kv.pools[0].free), c.S["requests"])
    h, ran = prefill(c, st, 1, B, req="dies", fail_after=1)
    assert len(ran) == 2 and h.state == "aborted" and c.arena.pins == {} and not c.arena.pending
    after = (sorted(c.idx[0].nodes), dict(c.arena.bound), set(c.arena.prot), list(c.kv.pools[0].free), c.S["requests"])
    assert (
        sorted(after[3]) == sorted(before[3])
        and after[:3] == before[:3]
        and after[4] == before[4]
        and c.S["aborted"] == 1
    )
    assert len(c.arena.free) == c.arena.slots - len(c.arena)
    c.check()
    h2, _ = prefill(c, st, 1, B, req="retry")  # the retry resumes as if nothing had happened
    assert h2.start == 12288
    c.kv.release(1)


def test_only_pages_below_the_highest_record_are_indexed():
    c, st = make()
    prefill(c, st, 0, toks((1, 23), tail=3))  # n = 2947: no grid point, no record, nothing is worth caching
    c.kv.release(0)
    assert len(c.idx[0]) == 0 and c.kv.pools[0].free_pages == c.kv.pools[0].n_pages - c.kv.pools[0].reserved
    prefill(c, st, 0, toks((1, 39), tail=3))  # n = 4995: one record at 4096: 32 pages, not the 39 full ones
    c.kv.release(0)
    assert len(c.idx[0]) == 32 and len(c.arena) == 1
    c.check()


def test_evicting_a_node_drops_its_record_and_the_lookup_falls_back_to_the_next_lower_one(caplog):
    caplog.set_level(logging.INFO, logger="vllm.qwen4.prefix")
    c, st = make()
    prefill(c, st, 0, A)
    c.kv.release(0)
    assert c.idx[0].evict(1) == 1  # the leaf = the page the 12288 record hangs on
    assert len(c.arena) == 2 and c.confirm(A) == 8192 and len(c.arena.free) == c.arena.slots - 2
    c.check()
    h, ran = prefill(c, st, 0, A, req="fall")
    assert (
        h.start == 8192
        and ran[0] == (8192, 12288)
        and h.ledger["evict"] == 128
        and h.ledger["hit"] == 8192
        and h.ledger["stride"] == 12160 - 8192
        and h.ledger["rec"] == 0
    )
    c.kv.release(0)
    # a record lost on its own (the arena took the slot) while its page is still resident: the next lower one is used, loss class tail_record
    k = (0, page_keys(A, SALT)[95])
    assert k in c.arena.bound
    c.arena.drop(k)
    h = c.begin(0, A, c.confirm(A), len(A) + 64, req="lost")
    assert h.start == 8192 and h.ledger["rec"] == 12288 - 8192
    c.commit(h)
    assert any("reason=tail_record" in r.getMessage() and "recompute=4096" in r.getMessage() for r in caplog.records)
    c.kv.release(0)
    c.check()


def test_an_adopted_node_keeps_the_record_the_adopting_lane_did_not_snapshot():
    """B-2 adoption moves a node onto the committing lane's page; the node's record link must survive when that lane does not snapshot the position itself (AUDIT_P3H 7.3 survivor B6: a prompt above the
    ladder threshold snapshots every k-th grid point only, so the link is not re-made by ``RecordArena.bind`` in the same commit).
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.record_arena import record_positions

    c, store = make(
        arena=8, ladder=((14000, 2),)
    )  # the shape of the real LADDER above 65,536 tokens, at this file's context
    prefill(c, store, 0, A)  # n = 12338 <= 14000: a record at every grid point 4096 / 8192 / 12288
    c.kv.release(0)  # the donor's pages are mapped by no lane: a recompute adopts them
    L = toks((1, 128), tail=50)  # n = 16434: its first 96 pages are A's; snapshots only at 8192 and 16384
    assert record_positions(len(L), 0, 4096, c.ladder, False) == [8192, 16384]
    idx = c.idx[c.kv.where(1)[0]]
    held = {k: n for k, n in idx.nodes.items() if n.record is not None}
    assert len(held) == 3, "the donor left three records"
    old_pages, adopted = {k: n.page for k, n in held.items()}, idx.adopted
    prefill(
        c, store, 1, L, start_pos=0
    )  # cold on another lane (the scheduler's start_pos 0): every node of A is adopted
    assert idx.adopted > adopted
    assert any(n.page != old_pages[k] for k, n in held.items()), "adoption must have moved a record-bearing node"
    for k, n in held.items():
        assert idx.nodes[k] is n and n.record is not None, "adoption dropped a node's record link"
    c.check()  # the arena's bound keys == the nodes that carry a record


def test_route_info_counts_a_chain_a_live_lane_maps_as_shared_not_as_a_loss_of_evictable_pages():
    """AUDIT_P3H 7.3 survivor C3: the hit chain's own pages leave the evictable set only if they WERE in it.  A chain a live lane still maps is not evictable already, so the other chain's unreferenced pages all count
    (subtracting the whole hit chain would under-report availability by the chain's length whenever another lane maps it: a router that sends fewer requests to the pair).
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import pages_needed

    c, store = make(
        arena=8, pages_per_pair=6 + 130
    )  # 130 data pages on pair 0: lane 0 maps 65 (chain A), lane 1 maps 65 and keeps 64 held pages (chain B) when it is released
    A8, B8 = toks((1, 64), tail=50), toks((2, 64), tail=50)
    prefill(c, store, 0, A8)  # A stays LIVE
    prefill(c, store, 1, B8)
    c.kv.release(1)
    pool = c.kv.pools[0]
    assert len(pool.free) == 1 and pool.evictable() == 64
    reserve = (
        len(A8) + 64 + 3 * PAGE
    )  # 68 pages: A's resume 8192 shares 64, 4 are fresh against 1 free + B's 64 evictable
    assert pages_needed(reserve + pk.EXTRA) == 68
    assert c.route_info(A8, None, reserve)[0] == (8192, True)


def test_two_concurrent_cold_prefills_of_one_prefix_keep_one_record_per_key():
    c, st = make()
    keys = page_keys(A, SALT)
    hs = []
    for lane in (0, 1):
        h = c.begin(lane, A, 0, len(A) + 64, req=f"c{lane}")
        hs.append(h)
        st.cur[lane] = (keys, 0)
    for end in (4096, 8192, 12288, 12338):
        for lane, h in enumerate(hs):
            st.cur[lane] = (keys, end)
            c.on_chunk(h, end, lane)
    assert len(c.arena.pending) == 6
    c.commit(hs[0])
    c.commit(hs[1])
    assert (
        len(c.arena) == 3
        and not c.arena.pending
        and len(c.arena.free) == c.arena.slots - 3
        and c.S["records_written"] == 3
    )
    c.kv.release(0)
    c.kv.release(1)
    c.check()
    assert c.confirm(A) == 12288


def test_a_failing_snapshot_gives_its_slot_back(expect_error):
    c, st = make()
    h = c.begin(0, A, 0, len(A) + 64)
    st.cur[0] = (page_keys(A, SALT), 4096)
    c.on_chunk(h, 4096, 0)
    assert len(h.pending) == 1
    st.snapshot = lambda b, s: 1 / 0
    with expect_error(ZeroDivisionError):
        c.on_chunk(h, 8192, 0)
    assert list(h.pending) == [4096] and len(c.arena.pending) == 1  # the slot reserved for the failed snapshot is back
    c.abort(h)
    c.kv.release(0)
    assert not c.arena.pending and len(c.arena.free) == c.arena.slots
    c.check()


def test_a_forgetful_ghost_set_never_breaks_the_identity():
    c, st = make(ghost_cap=2)  # only the last 2 seen / ever-recorded keys are remembered
    prefill(c, st, 0, A)
    c.kv.release(0)
    prefill(
        c, st, 0, toks((3, 96), tail=5), req="other"
    )  # pushes A's keys out of both ghost sets while A's pages and records stay resident
    c.kv.release(0)
    h, _ = prefill(c, st, 1, A, req="w")
    L = h.ledger
    assert L["hit"] == 12288 and sum(
        L[k] for k in ("hit", "unseen", "cap", "evict", "wrong_pair", "stride", "rec")
    ) == len(
        A
    )  # resident pages were seen / recorded, whatever the ghost sets forgot
    c.kv.release(1)


def test_a_refused_begin_changes_nothing(expect_error):
    c, st = make(pages_per_pair=pk.reserved_pages(4) + 140)
    prefill(c, st, 0, A)
    c.kv.release(0)
    before = (
        sorted(c.idx[0].nodes),
        dict(c.arena.bound),
        dict(c.arena.pins),
        sorted(c.kv.pools[0].free),
        c.kv.pools[0].lane_refs.copy(),
    )
    with expect_error(PoolFull, "more pages needed"):
        c.begin(
            1, A, 12288, 150 * PAGE, req="big"
        )  # needs 150 pages, the hit chain's 96 are referenced first and cannot be evicted for it
    after = (
        sorted(c.idx[0].nodes),
        dict(c.arena.bound),
        dict(c.arena.pins),
        sorted(c.kv.pools[0].free),
        c.kv.pools[0].lane_refs,
    )
    assert before[:4] == after[:4] and (before[4] == after[4]).all() and c.S["phantom"] == 0
    c.check()


# ---------------------------------------------------------------------------------------------------------------------- replay
class Audit:
    """Page bytes (the chain key of the prompt page written) + record bytes: nothing a lane or a node points at may be overwritten."""

    def __init__(self, c, st):
        self.c, self.st, self.pages, self.lanes = c, st, {}, {}

    def begin(self, lane, t, h):
        keys = page_keys(t, SALT)
        pg = lane_pages(self.c, lane)
        for j in range(h.start // PAGE, len(pg)):  # the resumed chunks write every page from the resume point on
            self.pages[(h.pair, pg[j])] = keys[j] if j < len(keys) else None
        self.lanes[lane] = (h.pair, keys)

    def check(self):
        c = self.c
        for lane, (pair, keys) in self.lanes.items():
            pg = lane_pages(c, lane)
            for j, k in enumerate(keys):
                assert self.pages[(pair, pg[j])] == k, f"lane {lane} page {j} overwritten"
        for p, idx in enumerate(c.idx):
            for n in idx.nodes.values():
                assert self.pages[(p, n.page)] == n.key, "node page overwritten"
                if n.record is not None:
                    assert self.st.content[n.record] == n.key, "record bytes are not the node's"
        c.check()


@pytest.mark.parametrize("seed", range(6))
def test_random_replay_keeps_every_book_and_the_ledger_identity(seed):
    rng = np.random.default_rng(seed)
    c, st = make(arena=5, pages_per_pair=pk.reserved_pages(4) + 300)
    au = Audit(c, st)
    stats = dict(hit=0, abort=0, refused=0, rec_evicted=0, wrong=0)
    live = {}

    def new_prompt():
        blocks = [(int(rng.integers(0, 2)), G) for _ in range(int(rng.integers(0, 4)))]
        part = int(rng.integers(0, G))
        segs = blocks + ([(int(rng.integers(0, 2)), part)] if part else [])
        t = toks(*segs, tail=int(rng.integers(0, PAGE))) if segs else toks((5, 1), tail=3)
        return t

    for _ in range(250):
        op, idle = rng.random(), [l for l in range(4) if l not in live]
        if op < 0.5 and idle:
            lane, t = int(rng.choice(idle)), new_prompt()
            pre = c.confirm(t)
            sp = pre if rng.random() < 0.7 else int(rng.integers(0, len(t) + 1))
            try:
                h = c.begin(lane, t, sp, len(t) + 64, req=f"q{_}")
            except PoolFull:
                stats["refused"] += 1
            else:
                keys = page_keys(t, SALT)
                st.want[lane] = (keys, h.start)
                c.restore(h, lane)
                au.begin(lane, t, h)
                if rng.random() < 0.15:
                    c.abort(h)
                    c.kv.release(lane)
                    au.lanes.pop(lane)
                    stats["abort"] += 1
                else:
                    for ch in plan_chunks(len(t), 4096, slot_rows=CTX, start=h.start):
                        st.cur[lane] = (keys, ch.end)
                        c.on_chunk(h, ch.end, lane)
                    c.commit(h)
                    live[lane] = h
                    stats["hit"] += h.start > 0
                    stats["wrong"] += h.ledger["wrong_pair"] > 0
        elif op < 0.85 and live:
            lane = int(rng.choice(list(live)))
            c.kv.release(lane)
            live.pop(lane)
            au.lanes.pop(lane)
        elif op < 0.93:
            c.idx[int(rng.integers(2))].evict(int(rng.integers(1, 40)))
        elif len(c.arena):
            k = list(c.arena.bound)[int(rng.integers(len(c.arena)))]
            if not c.arena.pins.get(k):
                c.arena.drop(k)
                stats["rec_evicted"] += 1
        au.check()
    S = c.S
    assert S["prompt"] == sum(
        S[k] for k in ("hit", "unseen", "cap", "evict", "stride", "rec", "wrong_pair")
    )  # the identity, summed
    assert (
        stats["hit"] > 8
        and stats["abort"] > 2
        and stats["rec_evicted"] > 2
        and S["records_skipped"] + c.arena.evicted > 0
    ), (stats, S)


def test_every_request_emits_one_machine_readable_probe_line(caplog):
    """D-627 probe: `APC req {json}` per request, the parts sum to n, the hit equals what the prefill resumed from."""
    import json

    caplog.set_level(logging.INFO, logger="vllm.qwen4.prefix")
    c, st = make()
    prefill(c, st, 0, A, req="cold")
    c.kv.release(0)
    h, _ = prefill(c, st, 0, A, req="warm")
    c.kv.release(0)
    rows = [
        json.loads(r.getMessage()[len("APC req ") :]) for r in caplog.records if r.getMessage().startswith("APC req ")
    ]
    assert [r["req"] for r in rows] == ["cold", "warm"]
    for r in rows:
        assert sum(r[k] for k in ("hit", "unseen", "cap", "evict", "wrong_pair", "stride", "rec")) == r["n"]
    assert rows[0]["hit"] == 0 and rows[1]["hit"] == h.start > 0 and rows[1]["resume"] == h.start
