# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the paged index pool under the REAL prefix cache (``PrefixCache`` + ``SharedPairPool`` + ``PagedIdx``, host fake pool ``idx_pool.IdxPool``): hit == cold after an intervening request.

Why: W-A v3d (A8 H1 X) found that the LANE-BOUND index slab is not part of the prefix-cache record, so any request that runs on the donor's lane between the donor and the hit overwrites the keys the hit reads
(a hit is silently != cold).  The paged pool has no per-lane slab: index page id == KV page id, refcounted and held by the prefix index like the KV page, so the hit maps the SAME index pages.  These tests run the
scenarios on real code, with block ``b`` of a request holding a key that is a function of the tokens ``[0, 4 b + 4)`` (as a real index key is of its whole prefix), so a stale or foreign page is visible:

* hit after an intervening request on the SAME lane (cold donor, a different prompt on the donor's lane, a scrub of the donor lane, the hit): the hit's keys equal the cold keys, block for block;
* two lanes share the cached pages while both write their own tail (neither writer ever targets a shared page; the shared pages are bit-identical before / after);
* eviction + page reuse + ``_adopt``: the donor's pages are evicted for an intervening request and reused; the re-request misses, rebuilds, the node adopts the lane's pages; keys == cold; a later hit reads them;
* decode writers (``kv_rows.PagedRows.idx_tile``) of a hit lane write only the lane's own pages;
* no copy-on-write exists: ``PagedIdx.chunk_pages`` REFUSES a chunk that targets a shared page (a write below the resume position of a hit lane), so a violation is loud, not a silent corruption of every sharer.
  ``mutants_idx_wire_v6.py`` removes that guard and the ``resume`` start of the hit prefill once each.

No device.   env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml python -m pytest --confcutdir=tests tests/test_paged_idx_prefix_hit_no_device.py
"""

import hashlib

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn import idx_pool as ip
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx as pi
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_kv as pk
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.driver import plan_chunks
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import BLOCKS, PAGE, SCRATCH
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.prefix_cache import PrefixCache
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.prefix_index import page_keys
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.shared_pool import SharedPairPool


def expect(exc, pattern):
    return pytest.raises(exc, match=pattern)  # allow-pytest.raises: no repo-level fixture under --confcutdir


SALT = b"w0"
CTX = 5 * 4096
LAYERS = 2  # the pool of every QSA layer is written / read by the same page ids; two are enough to see a per-layer slip
GEN = 24


def toks(*segs, tail=0, tailv=7):
    """Token ids: ``(value, pages)`` runs of whole pages + ``tail`` trailing tokens of value ``tailv``."""
    return np.concatenate(
        [np.full(PAGE * c, v, dtype=np.int64) for v, c in segs] + [np.full(tail, tailv, dtype=np.int64)]
    )


def index_keys(t, nb):
    """bf16 ``[nb, 128]``: key of block b = f(tokens [0, 4 b + 4)): a block computed under another prefix differs (hit == cold is bit-checkable)."""
    out, h = np.zeros((nb, pi.DIM), dtype=np.float32), b"k"
    for b in range(nb):
        h = hashlib.blake2b(h + np.asarray(t[4 * b : 4 * b + 4], dtype="<i8").tobytes(), digest_size=8).digest()
        out[b] = np.random.default_rng(int.from_bytes(h, "little")).normal(size=pi.DIM)
    return ip.bf16(out)


class Rig:
    """A real shared-pool ``PagedKV`` + ``PrefixCache`` + ``PagedIdx`` with a host pool per QSA layer; ``run`` = what the driver does around the cache plus the index writes of the cold / resumed prefill."""

    def __init__(self, pages_per_pair=None, lanes_h=2):
        self.kv = pk.PagedKV(h=lanes_h, pool_users=4, ctx=CTX, pages_per_pair=pages_per_pair, pool_cls=SharedPairPool)
        self.px = pi.PagedIdx(self.kv, layers=LAYERS)
        self.pools = self.px.host_pools()
        self.cache = PrefixCache(self.kv, SALT, arena_slots=8)
        self.pool = self.kv.pools[0]

    def pages(self, lane):
        return self.px.lane_pages(0, self.kv.where(lane)[1]).tolist()

    def run(self, lane, t, *, gen=GEN, start_pos=None):
        """begin -> prefill chunks from ``h.start`` (index blocks through ``chunk_pages`` + ``write_prefill``) -> commit -> ``gen`` decode steps (``idx_tile`` writers); returns (handle, pages written, decode tiles)."""
        n, pair, user = len(t), 0, self.kv.where(lane)[1]
        want = index_keys(np.concatenate([t, np.full(gen, 9, dtype=np.int64)]), (n + gen) // 4)
        h = self.cache.begin(
            lane, t, self.cache.confirm(t) if start_pos is None else start_pos, n + gen + 8, req=f"lane{lane}"
        )
        before = [len(p.writes) for p in self.pools]
        for ch in plan_chunks(n, 4096, slot_rows=CTX, start=h.start):
            nb = ch.end // 4 - ch.start // 4  # complete blocks of this chunk (the open block lives in the ring)
            tab = self.px.chunk_pages(pair, user, ch.start, nb)  # the guard runs here
            for pool in self.pools:
                ip.write_prefill(pool, tab, want[ch.start // 4 : ch.end // 4])
            self.cache.on_chunk(h, ch.end, lane)
        self.cache.commit(h)
        tiles = []
        rm = self.kv.rowmaps[pair]
        for pos in range(
            n, n + gen
        ):  # decode: the writer of lane ``user`` at ``pos`` writes block row (pos >> 2) & 31 of tile ``idx_tile``
            tile = int(rm.idx_tile([user], [pos], [True])[0])
            tiles.append(tile)
            if pos % 4 == 3:  # the block completes
                for pool in self.pools:
                    ip.write_decode(pool, [tile], [pos], [want[pos // 4]])
        wrote = sorted({w for p, b in zip(self.pools, before) for w in p.writes[b:]})
        h.want, h.n_blocks = want, (n + gen) // 4
        return h, wrote, tiles

    def keys(self, lane, nb):
        """What the lane READS through its page row (``contract.snapshot``'s ``qsa_index_keys``): per layer, ``[nb, 128]``."""
        return [self.px.read_keys(p.k, 0, self.kv.where(lane)[1], nb).numpy() for p in self.pools]

    def assert_cold(self, lane, h, nb=None):
        nb = h.n_blocks if nb is None else nb
        for got in self.keys(lane, nb):
            assert np.array_equal(got, h.want[:nb]), "the lane reads keys that differ from a cold computation"

    def check(self):
        self.cache.check()
        self.pool.check()


A = toks((1, 96), tail=50)  # n = 12338: records at 4096, 8192, 12288 (a hit resumes at 12288)
B = toks((2, 96), tail=50, tailv=5)  # a different prompt of the same length
A2 = toks((1, 96), (3, 8), tail=17, tailv=4)  # A's 96 pages + new content: hits A at 12288


def test_hit_after_an_intervening_request_and_a_scrub_on_the_donor_lane_equals_cold():
    r = Rig()
    h1, _, _ = r.run(0, A)
    donor = r.pages(0)
    shared = donor[:96]
    r.assert_cold(0, h1)
    r.kv.release(0)
    snap = [p.k[shared].copy() for p in r.pools]
    h2, w2, _ = r.run(0, B)  # an intervening request on the SAME lane: different tokens, its own pages
    assert not set(w2) & set(shared) and not set(r.pages(0)) & set(shared)
    r.assert_cold(0, h2)
    r.kv.release(0)
    # the scrub of the A8 window (rewrite blocks [0, 75) of the donor lane): through a released lane the table is all scratch, so it can only hit the scratch page
    for p in r.pools:
        before = len(p.writes)
        ip.write_prefill(p, r.px.chunk_pages(0, 0, 0, 75), np.zeros((75, pi.DIM)))
        assert set(p.writes[before:]) == {SCRATCH}
    for p, s in zip(r.pools, snap):
        assert np.array_equal(p.k[shared], s)  # the cached pages are untouched
    assert r.cache.confirm(A2) == 12288
    h3, w3, tiles = r.run(0, A2)  # the hit
    assert h3.start == 12288 and r.pages(0)[:96] == shared  # the SAME page ids: the index page IS the KV page
    assert not set(w3) & set(shared) and not set(tiles) & set(
        shared
    )  # every write of the hit lane is above its resume page
    r.assert_cold(
        0, h3
    )  # blocks [0, 3072) come from the donor, the rest from the hit's own chunks: all equal to the cold keys
    for p, s in zip(r.pools, snap):
        assert np.array_equal(p.k[shared], s)
    r.kv.release(0)
    r.check()


def test_two_lanes_share_the_cached_pages_and_each_writes_only_its_own_tail():
    r = Rig()
    r.run(0, A)
    shared = r.pages(0)[:96]
    r.kv.release(0)
    snap = [p.k[shared].copy() for p in r.pools]
    hA, wA, tA = r.run(0, A)  # two hits on the same chain, both lanes live at once
    hB, wB, tB = r.run(1, A2)
    assert hA.start == hB.start == 12288
    assert r.pages(0)[:96] == r.pages(1)[:96] == shared and all(r.pool.lane_refs[p] == 2 for p in shared)
    assert not (set(wA) | set(wB) | set(tA) | set(tB)) & set(shared)
    assert not set(wA) & set(wB) and not set(tA) & set(tB)  # their own pages are distinct
    r.assert_cold(0, hA)
    r.assert_cold(1, hB)
    for p, s in zip(r.pools, snap):
        assert np.array_equal(p.k[shared], s)
    r.kv.release(0)
    r.assert_cold(1, hB)  # the other sharer is unaffected by the first one's release
    r.kv.release(1)
    r.check()


def test_eviction_and_page_reuse_never_serve_a_stale_page():
    r = Rig(
        pages_per_pair=pk.reserved_pages(4) + 110
    )  # about one request's worth: a second request evicts the first one's cached pages
    h1, _, _ = r.run(0, A)
    old = r.pages(0)[:96]
    r.kv.release(0)
    assert r.cache.confirm(A) == 12288
    h2, _, _ = r.run(0, B)  # the intervening request reclaims the donor's pages leaf first and reuses their ids
    reused = set(old) & set(r.pages(0))
    assert reused and r.cache.idx[0].evicted > 0
    r.assert_cold(0, h2)
    r.kv.release(0)
    assert r.cache.confirm(A) < 12288  # the chain is truncated from the tail: no deep record any more
    h3, w3, _ = r.run(0, A)  # a miss (or a shallow hit): rebuilt on pages that held B's keys a moment ago
    r.assert_cold(0, h3)
    new = r.pages(0)
    r.kv.release(0)
    r.check()
    assert r.cache.confirm(A2) == 12288  # the chain stands on the rebuilt pages, the deep record is back
    assert all(r.cache.idx[0].nodes[k].page in new for k in page_keys(A, SALT)[:96])
    h4, w4, tiles = r.run(1, A2)
    assert h4.start == 12288 and r.pages(1)[:96] == new[:96] and not set(w4) & set(new[:96])
    r.assert_cold(1, h4)
    r.kv.release(1)
    r.check()


def test_selection_of_a_hit_lane_equals_the_cold_lane_s_with_stale_pages_around():
    """The S1 scorer + the top-k of the hit lane over its page row equal those of a cold lane that holds the same keys in other pages (the decode pages hold the previous tenant's keys)."""
    r = Rig()
    r.run(0, A)
    r.kv.release(0)
    r.run(0, B)  # leaves B's keys in the pages it used, then frees them (the donor's pages are held and untouched)
    r.kv.release(0)
    assert any(r.pools[0].k[p].any() for p in r.pool.free)  # the free list holds pages with the previous tenant's keys
    h, _, _ = r.run(1, A2)  # the hit lane: its own pages come from that free list
    rng = np.random.default_rng(0)
    q, gate = rng.normal(size=(4, pi.DIM)), rng.normal(size=4)
    valid = h.n_blocks
    row = r.px.page_row(0, 1, r.px.max_pages)
    got = ip.score_paged(r.pools[0], row, q, gate, valid, 4096, bounded=False)
    cold = ip.IdxPool(r.kv.n_pages)  # a fresh pool: the cold lane's keys on a page row of its own
    cold_row = np.arange(r.pool.reserved, r.pool.reserved + 4096 // BLOCKS)
    ip.write_prefill(cold, cold_row[: -(-valid // BLOCKS)], h.want[:valid])
    ref = ip.score_paged(cold, cold_row, q, gate, valid, 4096, bounded=False)
    assert np.array_equal(got, ref) and (got[valid:] == ip.NEG).all()  # stale columns are masked (NEG), live ones equal
    assert np.array_equal(ip.topk_ref(got, valid, 64), ip.topk_ref(ref, valid, 64))
    r.kv.release(1)


def test_adopt_moves_the_nodes_to_the_new_lane_pages_and_the_old_pages_are_free_not_shared():
    r = Rig()
    r.run(0, A)
    old = r.pages(0)[:96]
    r.kv.release(0)
    h, _, _ = r.run(
        0, A, start_pos=0
    )  # the scheduler counted no hit: the lane recomputes the whole prefix on pages of its own
    new = r.pages(0)
    assert h.start == 0 and not set(new[:96]) & set(old)
    r.assert_cold(0, h)
    assert all(
        r.cache.idx[0].nodes[k].page == p for k, p in zip(page_keys(A, SALT)[:96], new)
    )  # ``_adopt``: the node stands on the lane's copy
    assert not any(r.pool.held[p] for p in old) and set(old) <= set(r.pool.free)
    r.kv.release(0)
    h2, w2, _ = r.run(1, A2)
    assert h2.start == 12288 and r.pages(1)[:96] == new[:96] and not set(w2) & set(new[:96])
    r.assert_cold(1, h2)
    r.kv.release(1)
    r.check()


def test_a_chunk_below_the_resume_page_of_a_hit_lane_is_refused_not_written():
    r = Rig()
    r.run(0, A)
    shared = r.pages(0)[:96]
    r.kv.release(0)
    h = r.cache.begin(1, A2, 12288, len(A2) + 64)
    user = r.kv.where(1)[1]
    assert r.pages(1)[:96] == shared and h.start == 12288
    for p0, nb in (
        (0, 32),
        (4096, 64),
        (12288 - PAGE, 64),
    ):  # a write below ``resume`` (the lane-bound bug class: rewriting the donor's blocks)
        with expect(ValueError, "shared with the prefix cache or another lane"):
            r.px.chunk_pages(0, user, p0, nb)
    tab = r.px.chunk_pages(0, user, 12288, 40)  # from the resume page on: the lane's own pages
    assert not set(tab.tolist()) & set(shared) and (r.pool.lane_refs[tab] == 1).all()
    # a device of the OTHER pair gets the scratch page whatever the range (nothing real is written there)
    assert (r.px.chunk_pages(0, user, 0, 32, device_pair=1) == SCRATCH).all()
    r.cache.abort(h)
    r.kv.release(1)
    r.check()


def test_a_page_mapped_by_two_lanes_is_refused_even_when_the_index_does_not_hold_it():
    """The refcount clause of the guard on its own (a state the pool cannot reach today: every multiply-mapped page is held): defence in depth that a later change to ``hold`` cannot silently drop."""
    r = Rig()
    r.cache.begin(0, A, 0, len(A) + 64)
    own = r.pages(0)[5]
    assert not r.pool.held[own]
    r.px.chunk_pages(0, 0, 5 * PAGE, 32)  # one owner: fine
    r.pool.lane_refs[own] += 1  # a second mapper appears
    with expect(ValueError, "shared with the prefix cache or another lane"):
        r.px.chunk_pages(0, 0, 5 * PAGE, 32)
    r.pool.lane_refs[own] -= 1
    r.px.chunk_pages(0, 0, 5 * PAGE, 32)


def test_a_cold_lane_may_write_its_pages_until_commit_and_a_released_lane_writes_scratch_only():
    r = Rig()
    h = r.cache.begin(0, A, 0, len(A) + 64)
    user = r.kv.where(0)[1]
    r.px.chunk_pages(0, user, 0, 1024)  # the cold prefill's own pages: not indexed, one owner
    r.cache.abort(h)
    r.kv.release(0)
    assert (r.px.chunk_pages(0, user, 0, 1024) == SCRATCH).all()  # unmapped lane: scratch only
    r.check()


def test_the_p1_pool_has_no_sharing_and_the_guard_is_a_no_op():
    pkv = pk.PagedKV(h=2, pool_users=4, ctx=CTX)  # PairPool (no prefix cache)
    px = pi.PagedIdx(pkv, layers=1)
    pkv.reserve(0, 3000)
    assert len(px.chunk_pages(0, 0, 0, 100)) == 4


def cold_on_pair(r, lane, t):
    """A cold prefill of ``t`` on ``lane`` (any pair) through the guard, committed to the prefix index (``Rig.run`` is pair 0 only: the host pool of the Rig is one per layer, so a second pair's page ids would collide in it)."""
    pair, user = r.kv.where(lane)
    h = r.cache.begin(lane, t, 0, len(t) + 64)
    for ch in plan_chunks(len(t), 4096, slot_rows=CTX, start=h.start):
        r.px.chunk_pages(pair, user, ch.start, ch.end // 4 - ch.start // 4)
        r.cache.on_chunk(h, ch.end, lane)
    r.cache.commit(h)
    return h


def test_the_guard_looks_at_the_pool_of_the_chunk_s_pair_not_at_pair_0():
    """W3-A5: every other guard case runs on pair 0, where a guard that always consulted pair 0's pool is indistinguishable from the right one.  Here the sharing exists on pair 1 only (lanes 2, 3 of the two-pair Rig)."""
    r = Rig()
    cold_on_pair(r, 2, A)
    donor = r.kv.where(2)[1]
    shared = r.px.lane_pages(1, donor)[:96].tolist()
    r.kv.release(2)
    h = r.cache.begin(3, A2, 12288, len(A2) + 64)
    pair, user = r.kv.where(3)
    assert pair == 1 and h.start == 12288 and r.px.lane_pages(1, user)[:96].tolist() == shared
    pool0, pool1 = r.kv.pools
    assert pool1.held[shared].all() and not pool0.held.any()  # shared on pair 1; pair 0's pool knows no sharing at all
    for p0, nb in ((0, 32), (4096, 64), (12288 - PAGE, 64)):
        with expect(ValueError, "shared with the prefix cache or another lane"):
            r.px.chunk_pages(1, user, p0, nb)
    tab = r.px.chunk_pages(1, user, 12288, 40)  # from the resume page on: the lane's own pages
    assert not set(tab.tolist()) & set(shared) and (pool1.lane_refs[tab] == 1).all()
    # pair 0 is a different pool: a cold lane there writes its own pages freely, and its guard does not see pair 1's sharing
    h0 = r.cache.begin(0, B, 0, len(B) + 64)
    r.px.chunk_pages(0, r.kv.where(0)[1], 0, 1024)
    r.cache.abort(h0)
    r.cache.abort(h)
    r.kv.release(3)
    r.kv.release(0)
    r.check()


def test_a_misaligned_chunk_start_is_refused_with_the_page_boundary_message_even_when_the_chunk_also_runs_past_the_pool():
    """W3-A6: ``PagedIdx.chunk_pages`` and ``idx_pool.chunk_pages`` make the same check; the wrapper's copy runs first, so the message is the page-boundary one whatever the chunk length (without the copy, a start near the end of the lane's row would raise ``runs past`` instead)."""
    r = Rig()
    r.cache.begin(0, A, 0, len(A) + 64)
    row = r.px.page_row(0, 0)
    seen = set()
    for p0, nb in ((1, 32), (PAGE + 4, 64), ((len(row) - 1) * PAGE + 4, 64), (len(row) * PAGE - 100, 4096)):
        msgs = []
        for call in (lambda: r.px.chunk_pages(0, 0, p0, nb), lambda: ip.chunk_pages(row, p0, nb)):
            with expect(ValueError, "a chunk starts on a page boundary, got") as e:
                call()
            msgs.append(str(e.value))
        assert msgs[0] == msgs[1] == f"a chunk starts on a page boundary, got {p0}", msgs
        seen.add(msgs[0])
    assert len(seen) == 4
    r.px.chunk_pages(0, 0, PAGE, 32)  # an aligned start of the same lane is fine
