"""CPU tests of the P prefix cache (pf_two_node/p_prefix.py): FakeP harness, no device, no ttnn.
Run: /mnt/tt-data/ssinghal/tests/tt-metal/python_env/bin/python -m pytest -q -p no:cacheprovider --noconftest pf_two_node/tests/test_p_prefix_cpu.py  (from the worktree root)"""

import json
import os

import numpy as np
import pytest

from pf_two_node import p_prefix as PP


def ids_of(seed, n):
    return np.random.default_rng(seed).integers(0, 129280, size=n, dtype=np.uint32)


def fake_serve(store, ids, n, align=512):
    """what the P serve loop does for one request on the store (no device): -> Decision | None"""
    d = store.begin(ids, n, align)
    if d is not None:
        store.commit(d, ids)
    return d


# ---- key / rules ---------------------------------------------------------------------------------------------------------------------------
def test_chain_is_prefix_closed_and_block_sensitive():
    a = ids_of(1, 5000)
    ca = PP.chain_hashes(a)
    assert len(ca) == 5000 // 512
    b = a.copy()
    b[3000] += 1  # block 5
    cb = PP.chain_hashes(b)
    assert ca[:5] == cb[:5] and all(x != y for x, y in zip(ca[5:], cb[5:]))
    assert PP.chain_hashes(a[:2048]) == ca[:4]
    assert PP.chain_hashes(a, salt=b"x") != ca
    assert PP.key_at(ca, 1024) == ca[1]
    assert PP.key_at(ca, 1000) is None and PP.key_at(ca, 512 * 99) is None and PP.key_at(ca, 0) is None


def test_last_start_matches_resume_c():
    # resume_c [M pf2P]: B = first 15,000 ids, cap_align 512 -> end 14,848, last_start 12,160; small delta B=12,000: end 11,776, last_start 9,088
    assert PP.plan_end(15000, 512) == (14848, 14848)
    assert PP.last_start_exact(14848) == 12160
    assert PP.plan_end(12000, 512) == (11776, 11776) and PP.last_start_exact(11776) == 9088
    assert PP.chunk_plan(10240, 14848, 12160) == [(10240, 12160, False), (12160, 14848, True)]
    assert PP.chunk_plan(0, 10240, PP.last_start_exact(10240)) == [(0, 5120, False), (5120, 7552, False), (7552, 10240, True)]


def test_floor_is_3072_at_512_alignment():
    st = PP.ResidentStore(2, 102400)
    a = ids_of(2, 40000)
    fake_serve(st, a, 10300)  # cap 10,240
    assert st.slots[0].cap == 10240
    for delta, resumed in ((512, False), (2560, False), (3072, True), (4608, True)):
        n = 10240 + delta + 1  # end = (n-1)//512*512 = 10240 + delta
        base, why = st.peek(a, n, 512)
        assert (base == 10240) == resumed, (delta, base, why)
        if not resumed:
            assert why == "floor"


def test_resume_then_cold_decisions_and_grid():
    st = PP.ResidentStore(2, 102400)
    a = ids_of(3, 60000)
    d0 = fake_serve(st, a, 10300)
    assert d0.mode == "cold" and d0.base == 0 and d0.chunks[-1] == (7552, 10240, True)
    d1 = fake_serve(st, a, 15000)
    assert d1.mode == "resume" and d1.base == 10240 and d1.slot == d0.slot
    assert d1.chunks == [(10240, 12160, False), (12160, 14848, True)]
    assert st.slots[d1.slot].cap == 14848 and sum(e is not None for e in st.slots) == 1  # extended in place
    d2 = fake_serve(st, a, 12000)  # shorter than the resident prefix: cold into the other slot
    assert d2.mode == "cold" and d2.slot != d1.slot


def test_divergence_after_stored_prefix_is_cold_and_counted():
    st = PP.ResidentStore(2, 102400)
    a = ids_of(4, 60000)
    fake_serve(st, a, 20000)  # cap 19,968
    b = a.copy()
    b[15000:] = ids_of(5, b.size - 15000)  # compaction: the stored prompt is not a prefix any more
    d = fake_serve(st, b, 30000)
    assert d.mode == "cold" and d.reason == "mismatch" and st.stats["mismatch"] == 1


def test_hash_collision_guard():
    st = PP.ResidentStore(1, 102400)
    a = ids_of(6, 30000)
    fake_serve(st, a, 12000)
    e = st.slots[0]
    b = a.copy()
    b[100] ^= 1
    slot, base, why = st.lookup(b, 20000, chain=[e.key] * 40)  # forged chain: same key at the stored cap, different ids
    assert slot is None and why == "mismatch"  # rejected by the array_equal guard


def test_unservable_and_lru_and_pins():
    st = PP.ResidentStore(2, 102400)
    assert st.begin(ids_of(7, 200000), 200000, 512) is None and st.stats["unservable"] == 1  # over max_seq
    assert st.begin(ids_of(7, 400), 400, 512) is None  # too short
    ids = [ids_of(10 + i, 30000) for i in range(3)]
    t = [0.0]
    st.clock = lambda: t[0]
    for i in (0, 1):
        t[0] += 1
        fake_serve(st, ids[i], 20000)
    t[0] += 1
    d = fake_serve(st, ids[0], 25000)  # resume conv 0 -> its slot is now the most recent
    assert d.mode == "resume"
    t[0] += 1
    d2 = fake_serve(st, ids[2], 20000)  # evicts conv 1 (LRU)
    assert d2.mode == "cold" and len(d2.evicted) == 1 and st.stats["evictions"] == 1
    # in-flight pins: begin without commit keeps the slot busy and unmatchable
    d3 = st.begin(ids[0], 29000, 512)
    assert d3 is not None and d3.slot in st.busy
    d4 = st.begin(ids_of(99, 30000), 30000, 512)
    assert d4 is not None and d4.slot != d3.slot
    assert st.begin(ids_of(98, 30000), 30000, 512) is None and st.stats["no_free_slot"] == 1  # both slots busy
    st.abort(d3)
    assert st.slots[d3.slot] is None and d3.slot not in st.busy


def test_release_hint():
    st = PP.ResidentStore(2, 102400)
    a = ids_of(8, 30000)
    fake_serve(st, a, 20000)
    k = st.slots[0].key
    assert st.release_key(k) and st.slots[0] is None and not st.release_key(k)


# ---- equivalence with the deployed v2 selection loop (test_p_queue_v2.py:435-455) -------------------------------------------------------------
class V2Reference:
    """the v2 loop, copied: list of dict(ids, cap, t); returns (mode, base)"""

    def __init__(self, nslot, max_seq):
        self.res = [None] * nslot
        self.nslot, self.max_seq, self.tick = nslot, max_seq, 0

    def serve(self, ids, n, align=512):
        end, cap = PP.plan_end(n, align)
        ls = PP.last_start_exact(end)
        chunks = PP.chunk_plan(0, end, ls)
        if end < 512 or chunks[-1][0] + 5120 > self.max_seq or chunks[-1][1] - chunks[-1][0] > 5120:
            return None
        best = None
        for i, e in enumerate(self.res):
            if e is None or e["cap"] <= 0 or e["cap"] % 32 or e["cap"] > ls or e["cap"] >= cap:
                continue
            m = e["cap"]
            if len(ids) >= m and np.array_equal(ids[:m], e["ids"]) and (best is None or m > self.res[best]["cap"]):
                best = i
        if best is not None:
            slot, base, mode = best, self.res[best]["cap"], "resume"
        else:
            free = [i for i, e in enumerate(self.res) if e is None]
            slot = free[0] if free else min(range(self.nslot), key=lambda i: self.res[i]["t"])
            base, mode = 0, "cold"
        self.tick += 1
        self.res[slot] = dict(ids=ids[:cap].copy(), cap=cap, t=self.tick)
        return mode, base


def conv_stream(rng, convs, turns, start=8000, step=(1500, 6000)):
    """random multi-turn conversations: (conv, ids prefix stream) with growing prompts; some turns fork (compaction)"""
    streams = {c: rng.integers(0, 129280, size=start + turns * step[1] + 100, dtype=np.uint32) for c in range(convs)}
    n = {c: start for c in range(convs)}
    reqs = []
    for _ in range(convs * turns):
        c = int(rng.integers(0, convs))
        n[c] += int(rng.integers(*step))
        if rng.random() < 0.07:  # compaction: diverge from a fresh position
            cut = int(rng.integers(1000, n[c] - 500))
            streams[c][cut:] = rng.integers(0, 129280, size=streams[c].size - cut, dtype=np.uint32)
        reqs.append((c, streams[c][: n[c]].copy()))
    return reqs


@pytest.mark.parametrize("k", [2, 4, 16])
def test_same_decisions_as_v2_reference(k):
    rng = np.random.default_rng(100 + k)
    st = PP.ResidentStore(k, 307200)
    ref = V2Reference(k, 307200)
    n_res = 0
    for c, ids in conv_stream(rng, convs=6, turns=14):
        a = fake_serve(st, ids, ids.size)
        b = ref.serve(ids, ids.size)
        assert (a is None) == (b is None)
        if a is not None:
            assert (a.mode, a.base) == b, (c, ids.size)
            n_res += a.mode == "resume"
    assert n_res > 0


def test_mirror_tracks_store_exactly():
    rng = np.random.default_rng(7)
    st = PP.ResidentStore(3, 307200)
    mi = PP.PMirror(3, 307200)
    mi.reset("e1")
    for c, ids in conv_stream(rng, convs=7, turns=12):
        base_pred, secs = mi.predict(ids, ids.size, 512)
        d = fake_serve(st, ids, ids.size)
        if d is None:
            continue
        assert base_pred == d.base, (c, ids.size, base_pred, d.base)
        assert secs == mi.p_seconds(d.end, d.base)
        mi.note_served(ids, d.cap, d.base, d.evicted)
    mi.reset("e2")  # a new P epoch empties the mirror
    assert not mi.caps


def test_p_seconds_model():
    mi = PP.PMirror(4, 102400, p_tps=48000.0)
    assert mi.p_seconds(96000, 0) == pytest.approx(2.0)
    assert mi.p_seconds(96000, 91392) == pytest.approx(0.12 + 4608 / 48000.0)  # resume_c: 0.25 s for 4.6k [M]


# ---- cross-check against the recorded AgentX data (pf_bringup/pfpc/sim_p_hit.py) ---------------------------------------------------------------
PROFILE = "/mnt/tt-data/ssinghal/dsv4-logs/program/image6_release/runs/b8_boot1/ax_art/profile_export.jsonl"
SIM = "/mnt/tt-data/ssinghal/dsv4-logs/program/pf_bringup/pfpc"


@pytest.mark.skipif(not os.path.exists(PROFILE), reason="recorded AgentX data not mounted")
def test_store_reproduces_recorded_hit_simulation():
    import sys

    sys.path.insert(0, SIM)
    import sim_p_hit as S

    R = S.load(PROFILE)
    sel = lambda r: r["N"] - r["cr"] >= 2700
    ref = S.sim(R, sel, 16, 3072, 10**9, True)  # floor 3,072 = 2,688 at the 512 grid
    # synthetic ids: one random stream per conversation; the prompt of a request = stream[:N] with the part above cache-read replaced when the stored prompt is not a prefix (compaction)
    rng = np.random.default_rng(0)
    nmax = max(r["N"] for r in R)
    stream = {c: rng.integers(0, 129280, size=nmax, dtype=np.uint32) for c in {r["c"] for r in R}}
    st = PP.ResidentStore(16, 10**9)
    st.chunk = PP.CHUNK
    prev = {}
    res = cold = 0
    for r in R:
        if not sel(r):
            continue
        s = stream[r["c"]]
        cp = prev.get(r["c"])
        if cp is not None and cp > r["cr"]:  # compaction: diverge below the stored cap
            s = s.copy()
            s[r["cr"] :] = rng.integers(0, 129280, size=s.size - r["cr"], dtype=np.uint32)
            stream[r["c"]] = s
        ids = s[: r["N"]]
        d = st.begin(ids, r["N"], 512)
        assert d is not None
        st.commit(d, ids)
        prev[r["c"]] = d.cap
        res += d.mode == "resume"
        cold += d.mode == "cold"
    assert res + cold == ref["n"]
    # the sim keeps ONE entry per conversation (a cold request below the floor replaces it); the store keeps the older, shorter prefix in its slot too (as P v2 does) and can resume from it:
    # never fewer resumes than the simulation (recorded B=8: 238 vs 233 of 302)
    assert res >= ref["res"] and res - ref["res"] <= 0.05 * ref["n"], (res, ref["res"])


def test_disabled_store_never_resumes():
    st = PP.ResidentStore(2, 102400, enabled=False)
    a = ids_of(9, 60000)
    assert fake_serve(st, a, 12000).mode == "cold"
    assert fake_serve(st, a, 30000).mode == "cold" and st.stats["resumed"] == 0
