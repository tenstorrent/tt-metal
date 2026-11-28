# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only tests of the host-tier prefix cache index (qwen36_resident/prefix_cache.py)."""
import random

from qwen36_resident.prefix_cache import PrefixCache, block_keys


def toks(n, seed):
    r = random.Random(seed)
    return [r.randrange(150000) for _ in range(n)]


def test_block_keys_chain():
    a = toks(3000, 1)
    ka, kb = block_keys(a, 1024), block_keys(a[:2048] + toks(952, 2), 1024)
    assert len(ka) == 2 and ka[0] == kb[0] and ka[1] == kb[1]  # (same first 2048 tokens)
    c = list(a)
    c[5] += 1
    assert block_keys(c, 1024)[0] != ka[0] and block_keys(c, 1024)[1] != ka[1]  # (a change propagates)


def test_lookup_longest_prefix_and_one_token_left():
    pc = PrefixCache(10**9)
    prompt = toks(5000, 3)
    pc.insert(prompt, 2048, "s2048", 100)
    pc.insert(prompt, 4096, "s4096", 100)
    assert pc.lookup(prompt + toks(300, 4)) == (4096, "s4096")  # (turn 2: the longest)
    assert pc.lookup(prompt[:4096]) == (2048, "s2048")  # (a hit must leave a token to prefill)
    assert pc.lookup(prompt[:4097]) == (4096, "s4096")
    assert pc.lookup(toks(5000, 5)) == (0, None)
    other = prompt[:3000] + toks(2000, 6)
    assert pc.lookup(other) == (2048, "s2048")  # (a shared prefix: the block before the divergence)


def test_lru_budget():
    pc = PrefixCache(250)
    p = [toks(2100, 10 + i) for i in range(3)]
    for i in range(3):
        assert pc.insert(p[i], 2048, i, 100)
    assert len(pc) == 2 and pc.lookup(p[0] + [1])[0] == 0  # (the oldest evicted)
    pc.lookup(p[1] + [1])  # (refreshes p[1])
    pc.insert(toks(2100, 20), 2048, 9, 100)
    assert pc.lookup(p[1] + [1])[1] == 1 and pc.lookup(p[2] + [1])[0] == 0
    assert not pc.insert(toks(2100, 21), 2048, 0, 300)  # (larger than the budget: not kept)
    assert pc.bytes <= pc.budget


def test_boundaries():
    pc = PrefixCache(1)
    assert pc.boundaries(1000) == [] and pc.boundaries(2600) == [2048] and pc.boundaries(4096) == [4096]


def test_peek_matches_lookup_without_side_effects():
    pc = PrefixCache(1e9, block=1024)
    a = toks(5000, 7)
    pc.insert(a, 4096, "snap", 10)
    stats = dict(pc.stats)
    order = list(pc._entries)
    assert pc.peek(a) == 4096 and pc.peek(toks(5000, 8)) == 0
    assert dict(pc.stats) == stats and list(pc._entries) == order  # (no count, no LRU touch)
    assert pc.lookup(a)[0] == pc.peek(a)


def test_swap_store_match_candidate_lru():
    """Strata S3's swap store: a resume replays the q consumed tokens (the next comes from the entry) or those and the
    next one; anything else misses; a split replay's first span is a candidate; LRU past the byte budget"""
    from qwen36_resident.prefix_cache import SwapStore

    sw = SwapStore(100)
    toks = list(range(10, 30))  # q = 20 consumed, next token 99
    assert sw.insert(toks, 99, "A", 40)
    assert sw.match(toks)[1:] == (20, 99)
    assert sw.match(toks + [99])[1:] == (20, 99)
    assert sw.match(toks + [98]) is None  # (another next token: not this request's continuation)
    assert sw.match(toks[:-1]) is None and sw.match(toks[:-1] + [7]) is None
    assert sw.candidate(toks[:8], 20) and sw.candidate(toks[:8], 21)
    assert not sw.candidate(toks[:8], 26) and not sw.candidate([0] + toks[1:8], 20)
    key = sw.match(toks + [99])[0]
    assert sw.take(key) == "A" and len(sw) == 0 and sw.match(toks) is None and sw.bytes == 0
    assert sw.insert([1, 2], 3, "B", 60) and sw.insert([4, 5], 6, "C", 60)  # (B evicted: 120 > 100)
    assert sw.match([1, 2]) is None and sw.match([4, 5, 6])[1:] == (2, 6) and sw.stats["evictions"] == 1
    assert not sw.insert([7], 8, "D", 101)  # (larger than the budget: refused)


def test_swap_store_unknown_next_token():
    """an entry without its next token (host-sampled, not yet seen): only a replay that carries one matches"""
    from qwen36_resident.prefix_cache import SwapStore

    sw = SwapStore(100)
    assert sw.insert([1, 2, 3], None, "A", 10)
    assert sw.match([1, 2, 3]) is None
    assert sw.match([1, 2, 3, 9])[1:] == (3, None) and sw.match([1, 2, 3, 4])[1:] == (3, None)


def test_swap_store_extra_tokens():
    """a replay up to EXTRA tokens past the next matches (a speculative step's commits); further, or another next
    token, does not"""
    from qwen36_resident.prefix_cache import SwapStore

    sw = SwapStore(100)
    assert sw.insert([1, 2, 3], 4, "A", 10)
    for extra in range(1, SwapStore.EXTRA + 1):
        assert sw.match([1, 2, 3, 4] + [9] * extra)[1:] == (3, 4)
    assert sw.match([1, 2, 3, 4] + [9] * (SwapStore.EXTRA + 1)) is None
    assert sw.match([1, 2, 3, 5, 9]) is None
    assert sw.candidate([1, 2], 3 + 1 + SwapStore.EXTRA) and not sw.candidate([1, 2], 3 + 2 + SwapStore.EXTRA)


def test_shared_parts_counted_once():
    """Strata (나): entries that hold the same part objects (a session's entries on their parent's KV pieces) count
    them once; a part's bytes leave with its last holder (eviction, replacement)"""
    pc = PrefixCache(900)
    a, b, c = object(), object(), object()
    p = toks(5000, 30)
    assert pc.insert(p, 2048, "s2048", 10 + 300, shared=[(a, 300)])
    assert pc.bytes == 310
    assert pc.insert(p, 4096, "s4096", 10 + 300 + 200, shared=[(a, 300), (b, 200)])
    assert pc.bytes == 310 + 210  # (a once)
    pc.insert(p, 2048, "s2048'", 10 + 300, shared=[(a, 300)])  # (replaced: a still held by both)
    assert pc.bytes == 520
    # a third entry pushes past the budget: the LRU one (s4096) goes, its b with it, a stays (s2048' holds it)
    assert pc.insert(toks(2100, 31), 2048, "x", 20 + 400, shared=[(c, 400)])
    assert pc.lookup(p + [1]) == (2048, "s2048'") and pc.bytes == 310 + 420 and pc.stats["evictions"] == 1
    assert not pc.insert(toks(2100, 32), 2048, "y", 10 + 900, shared=[(object(), 900)])  # (larger than the budget)
    while len(pc):
        pc._drop(next(iter(pc._entries)))
    assert pc.bytes == 0 and not pc._shared.refs


def test_swap_store_shared_parts():
    """the swap store counts the parts its entries share once too; take() releases an entry's share"""
    from qwen36_resident.prefix_cache import SwapStore

    sw = SwapStore(1000)
    a = object()
    t1, t2 = list(range(10, 40)), list(range(50, 90))
    assert sw.insert(t1, 7, "A", 5 + 300, shared=[(a, 300)]) and sw.insert(t2, 8, "B", 6 + 300, shared=[(a, 300)])
    assert sw.bytes == 311
    assert sw.take(sw.match(t1)[0]) == "A" and sw.bytes == 306
    assert sw.take(sw.match(t2)[0]) == "B" and sw.bytes == 0 and not sw._shared.refs


def test_host_tier_one_budget():
    """Strata (나): a HostTier over the prefix cache and the swap store counts their shared parts once across both and,
    past its budget, gives up prefix entries first (least recently used), swap entries only when no prefix entry is
    left; each store's own budget still caps it"""
    from qwen36_resident.prefix_cache import HostTier, SwapStore

    tier = HostTier(1000)
    pc, sw = tier.attach(PrefixCache(10**6)), tier.attach(SwapStore(10**6))
    a, b = object(), object()
    p1, p2 = toks(5000, 40), toks(5000, 41)
    assert pc.insert(p1, 2048, "P1", 10 + 400, shared=[(a, 400)])
    assert pc.insert(p2, 2048, "P2", 10 + 300, shared=[(b, 300)])
    assert tier.bytes == 720
    # a swap entry on P1's KV: a once in the tier (the stores count it each)
    t1 = list(range(100, 140))
    assert sw.insert(t1, 5, "S1", 50 + 400, shared=[(a, 400)])
    assert tier.bytes == 770 and pc.bytes == 720 and sw.bytes == 450
    # past the budget: P1 goes first (LRU) — a stays (S1 holds it), so only its own 10 bytes leave; then P2
    assert sw.insert(list(range(200, 240)), 6, "S2", 290, shared=[])
    assert pc.lookup(p1 + [1])[0] == 0 and tier.bytes <= tier.budget and tier.stats["evictions"] >= 1
    assert len(sw) == 2, "swap entries go only after every prefix entry"
    # with no prefix entry left, the oldest swap entry goes
    while len(pc):
        pc._drop(next(iter(pc._entries)))
    assert sw.insert(list(range(300, 340)), 7, "S3", 600, shared=[])
    assert len(sw) < 3 and tier.bytes <= tier.budget and sw.match(list(range(300, 340))) is not None
    for st in (pc, sw):
        while len(st):
            st._drop(next(iter(st._entries)))
    assert tier.bytes == 0 and not tier.shared.refs


def test_host_tier_reserve():
    """Strata (나): HostTier.reserve makes room before an entry is built (the budget holds while its host copies are
    made): the store's own budget first, then the tier's — a prefix entry gives up prefix entries only (never a swap
    entry), a swap entry prefix entries first, then older swap entries; larger than a budget -> False, nothing given up
    """
    from qwen36_resident.prefix_cache import HostTier, SwapStore

    tier = HostTier(1000)
    pc, sw = tier.attach(PrefixCache(600)), tier.attach(SwapStore(10**6))
    p1, p2 = toks(5000, 50), toks(5000, 51)
    assert pc.insert(p1, 2048, "P1", 300) and pc.insert(p2, 2048, "P2", 250)
    assert sw.insert(list(range(100, 140)), 5, "S1", 300)
    assert tier.bytes == 850
    # the prefix store's own budget (600): 550 + 100 fits only without P1 (its LRU)
    assert tier.reserve(pc, 100) and len(pc) == 1 and pc.lookup(p2 + [1])[0] == 2048 and tier.bytes == 550
    # the tier (1000): 550 + 500 needs P2 out too; a prefix entry never costs the swap entry
    assert tier.reserve(pc, 450) and len(pc) == 0 and len(sw) == 1 and tier.bytes == 300
    assert not tier.reserve(pc, 800) and len(sw) == 1, "past the tier with only swap entries left: no room, S1 kept"
    assert not tier.reserve(pc, 700) and len(sw) == 1, "past the prefix store's budget: refused before evicting"
    # a swap entry: prefix entries first, then the oldest swap entry
    assert pc.insert(toks(5000, 52), 2048, "P3", 200) and tier.bytes == 500
    assert tier.reserve(sw, 600) and len(pc) == 0 and len(sw) == 1 and tier.bytes == 300
    assert tier.reserve(sw, 900) and len(sw) == 0 and tier.bytes == 0
    assert not tier.reserve(sw, 1001) and pc.stats["evictions"] == 3 and sw.stats["evictions"] == 1


def test_trim_after_evictions(monkeypatch):
    """Strata (나): entries given up hand their pages back (malloc_trim, prefix_cache.TRIM) once TRIM_GB of them are
    freed — after their last references are gone (the call sees the given-up values collected), from inserts' and
    the tier's evictions and swap takes; a shared piece's bytes count when its last holder goes; TRIM_GB 0: never"""
    import weakref

    import qwen36_resident.prefix_cache as P

    class V:  # (an entry's value: collectable, so the trim call can see it is gone)
        pass

    calls, refs = [], {}

    def fake_trim(pad):
        assert pad == 0
        calls.append(sorted(k for k, w in refs.items() if w() is None))

    monkeypatch.setattr(P.TRIM, "fn", fake_trim)
    monkeypatch.setattr(P.TRIM, "freed", 0)
    monkeypatch.setattr(P, "TRIM_GB", 150e-9)  # (150 bytes)

    def val(name):
        v = V()
        refs[name] = weakref.ref(v)
        return v

    pc = PrefixCache(300)
    ps = [toks(4000, 70 + i) for i in range(6)]
    for i in range(3):
        assert pc.insert(ps[i], 2048, val(f"P{i}"), 100)
    assert calls == [] and P.TRIM.freed == 0
    assert pc.insert(ps[3], 2048, val("P3"), 100) and calls == [] and P.TRIM.freed == 100, "100 freed < 150: no trim"
    assert pc.insert(ps[4], 2048, val("P4"), 100) and calls == [["P0", "P1"]] and P.TRIM.freed == 0
    # the tier: reserve's evictions trim; a swap take's bytes count toward the next trim
    tier = P.HostTier(1000)
    pc2, sw = tier.attach(PrefixCache(10**6)), tier.attach(P.SwapStore(10**6))
    assert pc2.insert(ps[0], 2048, val("Q0"), 400) and sw.insert(list(range(50)), 7, val("S0"), 400)
    assert tier.reserve(pc2, 500) and calls[-1] == ["P0", "P1", "Q0"], "the tier gave Q0 up: trimmed after it"
    key, q, nxt = sw.match(list(range(50)) + [7])
    v = sw.take(key)
    assert P.TRIM.freed == 400 and len(calls) == 2
    del v
    assert pc2.insert(ps[1], 2048, val("Q1"), 100) and calls[-1] == ["P0", "P1", "Q0", "S0"]
    # shared pieces: their bytes are freed with their last holder
    piece = V()
    monkeypatch.setattr(P.TRIM, "freed", 0)
    pc3 = PrefixCache(10**6)
    assert pc3.insert(ps[2], 2048, val("R0"), 120, shared=[(piece, 100)])
    assert pc3.insert(ps[3], 3072, val("R1"), 130, shared=[(piece, 100)])
    pc3._drop(next(iter(pc3._entries)))
    assert P.TRIM.freed == 20, "the piece is still held by R1"
    pc3._drop(next(iter(pc3._entries)))
    assert P.TRIM.freed == 150
    # TRIM_GB 0: never
    monkeypatch.setattr(P, "TRIM_GB", 0.0)
    n = len(calls)
    assert pc.insert(ps[5], 2048, val("P5"), 300) and len(calls) == n and len(pc) == 1
