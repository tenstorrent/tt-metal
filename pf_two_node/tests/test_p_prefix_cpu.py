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
    slot, base, why, kind = st.lookup(b, 20000, chain=[e.key] * 40)  # forged chain: same key at the stored cap, different ids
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
        mi.note_served(ids, d.cap, d.resumed_cap, d.evicted)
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


@pytest.mark.parametrize("small", ["cont", "ckpt"])
def test_small_delta_modes(small):
    st = PP.ResidentStore(2, 307200, small=small)
    a = ids_of(21, 80000)
    d0 = st.begin(a, 40000, 512)
    st.commit(d0, a, ckpt="RING" if small == "ckpt" else None)  # ring checkpoint taken before the last chunk (at d0.last_start)
    e = st.slots[d0.slot]
    assert e.cap == 39936 and (e.ckpt_pos == d0.last_start if small == "ckpt" else e.ckpt_pos == -1)
    # AgentX-like delta: +1,700 tokens (end 41,472 = cap + 1,536): below the 3,072 floor
    d1 = st.begin(a, 41700, 512)
    assert d1.mode == "resume" and d1.kind == small and d1.slot == d0.slot and d1.resumed_cap == 39936
    if small == "cont":
        assert d1.base == 39936 and d1.chunks == [(39936, 41472, True)]
    else:
        assert d1.base == d0.last_start and d1.load_ckpt == "RING"
        assert d1.chunks[-1] == (d1.last_start, 41472, True) and d1.chunks[0][0] == d0.last_start
        assert d1.base <= d1.last_start
    # same request without the small-delta mode would have gone cold
    st2 = PP.ResidentStore(2, 307200)
    d = st2.begin(a, 40000, 512)
    st2.commit(d, a)
    assert st2.begin(a, 41700, 512).mode == "cold"


def test_cont_not_used_when_chunk_would_overrun_max_seq():
    st = PP.ResidentStore(1, 102400, small="cont")
    a = ids_of(22, 120000)
    d0 = st.begin(a, 99000, 512)
    st.commit(d0, a)
    d1 = st.begin(a, 99000 + 1700, 512)  # cap + 5,120 > max_seq: the model asserts start + chunk <= max_seq
    assert d1 is None or d1.mode == "cold"


@pytest.mark.parametrize("small", ["cont", "ckpt"])
def test_mirror_tracks_store_small_modes(small):
    rng = np.random.default_rng(31)
    st = PP.ResidentStore(3, 307200, small=small)
    mi = PP.PMirror(3, 307200, small=small)
    mi.reset("e")
    n_small = 0
    for c, ids in conv_stream(rng, convs=6, turns=12, step=(500, 2400)):
        base_pred, _ = mi.predict(ids, ids.size, 512)
        d = st.begin(ids, ids.size, 512)
        if d is None:
            continue
        st.commit(d, ids, ckpt="R" if small == "ckpt" else None)
        assert base_pred == d.base, (c, ids.size, d.kind, base_pred, d.base)
        n_small += d.kind in ("cont", "ckpt")
        mi.note_served(ids, d.cap, d.resumed_cap, d.evicted)
    assert n_small > 0


def test_same_end_is_a_zero_compute_hit_and_keeps_the_checkpoint():
    st = PP.ResidentStore(2, 307200, small="ckpt")
    a = ids_of(41, 80000)
    d0 = st.begin(a, 40000, 512)
    st.commit(d0, a, ckpt="RING")
    d1 = st.begin(a, 40100, 512)  # +100 tokens: end stays 39,936 = the resident cap
    assert d1.kind == "same" and d1.base == d1.cap == 39936 and d1.chunks == [] and d1.slot == d0.slot
    st.commit(d1, a)
    e = st.slots[d1.slot]
    assert e.cap == 39936 and e.ckpt == "RING" and e.ckpt_pos == d0.last_start
    st2 = PP.ResidentStore(2, 307200, small="ckpt", allow_same=False)  # sync-ack mode has no snapshot-only read path
    d = st2.begin(a, 40000, 512)
    st2.commit(d, a, ckpt="RING")
    assert st2.begin(a, 40100, 512).kind == "ckpt"  # falls back to the checkpoint restart


def test_ckpt_restart_after_a_divergence_near_the_end():
    st = PP.ResidentStore(2, 307200, small="ckpt")
    a = ids_of(42, 80000)
    d0 = st.begin(a, 40000, 512)
    st.commit(d0, a, ckpt="RING")
    b = a.copy()
    b[d0.cap - 1000 :] = ids_of(43, b.size - (d0.cap - 1000))  # the last 1,000 tokens of the stored prompt were rewritten (compaction near the end)
    d1 = st.begin(b, 42000, 512)
    assert d1.kind == "ckpt" and d1.base == d0.last_start and d1.slot == d0.slot  # diverged after the checkpoint position
    c = a.copy()
    c[d0.last_start - 100 :] = ids_of(44, c.size - (d0.last_start - 100))  # diverged BEFORE the checkpoint: cold
    st3 = PP.ResidentStore(2, 307200, small="ckpt")
    e0 = st3.begin(a, 40000, 512)
    st3.commit(e0, a, ckpt="RING")
    assert st3.begin(c, 42000, 512).mode == "cold"


# ---- new levers: checkpoint per turn (multi), grid checkpoints, cross-conversation prefix (xconv) ---------------------------------------------------
def serve_ck(st, ids, n, extra=None):
    d = st.begin(ids, n, 512)
    assert d is not None
    st.commit(d, ids, ckpt="R" if (st.small == "ckpt" and d.chunks) else None, ckpt_pos=d.chunks[-1][0] if d.chunks else None, extra=extra)
    return d


def test_multi_keeps_every_turns_checkpoint_and_resumes_after_an_earlier_divergence():
    st = PP.ResidentStore(2, 10**9, small="ckpt", multi=True)
    a = ids_of(51, 200000)
    for n in (30000, 33000, 36500, 40000, 44000):
        serve_ck(st, a, n)
    e = next(x for x in st.slots if x is not None)
    assert len(e.ckpts) == 5 and e.ckpt_pos == max(e.ckpts)
    b = a.copy()
    cut = 30500  # compaction: the prompt diverges at 30,500 (within 3 x 2,688 of ... no: far below the cap 43,520? -> only the near-cap rule applies)
    b[cut:] = ids_of(52, b.size - cut)
    d = st.begin(b, 46000, 512)
    assert d.kind == "cold"  # far below the cap: no in-place rewrite of a slot that may belong to another conversation (xconv off)
    st.abort(d)
    b2 = a.copy()
    cut2 = 41000  # diverged within 3 x 2,688 of the cap: same conversation, restart at the newest checkpoint <= 41,000
    b2[cut2:] = ids_of(53, b2.size - cut2)
    d2 = st.begin(b2, 46000, 512)
    assert d2.kind == "ckpt" and d2.base == max(q for q in e.ckpts if q <= cut2) and all(q <= d2.base for q in d2.keep_ckpts)


def test_single_mode_keeps_only_the_newest_checkpoint():
    st = PP.ResidentStore(2, 10**9, small="ckpt", multi=False)
    a = ids_of(54, 100000)
    for n in (30000, 33000, 36500):
        serve_ck(st, a, n)
    assert len(next(x for x in st.slots if x is not None).ckpts) == 1


def test_xconv_copies_a_shared_prefix_and_keeps_the_donor():
    st = PP.ResidentStore(3, 10**9, small="ckpt", multi=True, xconv=True, grid_max=65536)
    sysp = ids_of(60, 30000)  # shared system/tool prefix
    a = np.concatenate([sysp, ids_of(61, 70000)])
    b = np.concatenate([sysp, ids_of(62, 70000)])
    da = st.begin(a, 60000, 512)
    grid = {lo: "G" for lo, hi, last in da.chunks if lo % PP.CHUNK == 0 and 0 < lo <= 65536}
    st.commit(da, a, ckpt="R", ckpt_pos=da.chunks[-1][0], extra=grid)
    db = st.begin(b, 50000, 512)
    assert db.kind == "xconv" and db.donor_slot == da.slot and db.slot != da.slot and db.base == 25600 and db.base % PP.CHUNK == 0  # shared prefix 30,000 -> the grid checkpoint below it
    assert db.load_ckpt == "G" and set(db.keep_ckpts) == {q for q in grid if q <= db.base}
    assert da.slot in st.busy  # the donor is pinned while the copy runs
    st.commit(db, b, ckpt="R", ckpt_pos=db.chunks[-1][0], extra={lo: "G" for lo, hi, last in db.chunks if lo % PP.CHUNK == 0 and lo <= 65536 and lo > 0})
    assert da.slot not in st.busy and st.slots[da.slot] is not None and st.slots[da.slot].cap == da.cap  # donor untouched
    # without the lever the same request is cold and never rewrites the donor
    st2 = PP.ResidentStore(3, 10**9, small="ckpt", multi=True, xconv=False, grid_max=65536)
    d0 = st2.begin(a, 60000, 512)
    st2.commit(d0, a, ckpt="R", ckpt_pos=d0.chunks[-1][0], extra=grid)
    assert st2.begin(b, 50000, 512).kind == "cold" and st2.slots[d0.slot] is not None


def test_ckpt_max_trims_but_keeps_the_grid_region():
    st = PP.ResidentStore(1, 10**9, small="ckpt", multi=True, grid_max=20480, ckpt_max=6)
    a = ids_of(70, 400000)
    grid = {q: "G" for q in (5120, 10240, 15360, 20480)}
    d = st.begin(a, 30000, 512)
    st.commit(d, a, ckpt="R", ckpt_pos=d.chunks[-1][0], extra=grid)
    for n in (33000, 36000, 39000, 42000, 45000):
        serve_ck(st, a, n)
    e = st.slots[0]
    assert len(e.ckpts) == 6 and all(q in e.ckpts for q in grid)


import os as _os


@pytest.mark.skipif(not _os.path.exists(PROFILE), reason="recorded AgentX data not mounted")
def test_real_store_replay_reaches_the_expected_real_hit_bands():
    import sys as _sys

    _sys.path.insert(0, _os.path.dirname(__file__))
    import replay_store as RS

    R = RS.load(PROFILE, 0)
    hits = {}
    for name, kw in RS.SCEN.items():
        t, k, ca, st = RS.replay(R, 36, **kw)
        hits[name] = 1 - (t["P"] + t["D"]) / t["N"]
    v = list(hits.values())
    assert v[1] > v[0] and v[2] >= v[1] and v[4] >= v[2], hits  # more levers never lose
    assert hits["S2 ckpt(small deltas)+same"] > 0.93 and hits["S5 +cross-conv (xconv)"] > 0.945, hits


def test_seeded_base_slot_serves_first_turns_and_is_never_evicted():
    st = PP.ResidentStore(2, 10**9, small="ckpt", multi=True, xconv=True, grid_max=65536)
    sysp = ids_of(80, 40000)
    d = st.begin(sysp, len(sysp), 512)
    grid = {lo: "G" for lo, hi, last in d.chunks if lo % PP.CHUNK == 0 and 0 < lo <= 65536}
    st.commit(d, sysp, ckpt="R", ckpt_pos=d.chunks[-1][0], extra=grid)
    st.slots[d.slot].pins = 1
    for i in range(4):  # many conversations that start with the seed: each is a first turn resumed from the base slot (copy), the base stays
        a = np.concatenate([sysp, ids_of(81 + i, 60000)])
        x = st.begin(a, 55000, 512)
        assert x.kind in ("xconv", "ckpt") and x.base == 37248 and x.slot != d.slot, (i, x.kind, x.base)  # (with the only other slot busy as donor the request rewrites that conversation slot in place)
        st.commit(x, a, ckpt="R", ckpt_pos=x.chunks[-1][0])
    assert st.slots[d.slot] is not None and st.slots[d.slot].cap == d.cap  # pinned base survived 4 other conversations in 2 slots


def test_both_mode_uses_cont_for_small_deltas_and_ckpt_for_divergence():
    st = PP.ResidentStore(2, 10**9, small="both", multi=True)
    a = ids_of(90, 120000)
    d0 = st.begin(a, 40000, 512)
    st.commit(d0, a, ckpt="R", ckpt_pos=d0.chunks[-1][0])
    d1 = st.begin(a, 41700, 512)
    assert d1.kind == "cont" and d1.base == d0.cap and d1.chunks == [(d0.cap, 41472, True)]
    st.commit(d1, a, ckpt="R", ckpt_pos=d1.chunks[-1][0])
    b = a.copy()
    cut = 40500
    b[cut:] = ids_of(91, b.size - cut)  # divergence near the cap
    d2 = st.begin(b, 46000, 512)
    assert d2.kind == "ckpt" and d2.base <= cut


# ---- find_ckpt (P_GRID_REUSE) ---------------------------------------------------------------------------------------------------------------
def test_find_ckpt_reuses_shared_prefix_ring():
    st = PP.ResidentStore(4, 307200, small="ckpt", multi=True, grid_max=65536)
    sysp = ids_of(5, 30000)
    a = np.concatenate([sysp, ids_of(6, 20000)])
    d = st.begin(a, len(a), 512)
    ring = {7: np.ones(3)}
    st.commit(d, a, extra={5120: ring, 25600: ring})
    b = np.concatenate([sysp, ids_of(7, 20000)])  # same system prompt, different conversation
    assert st.find_ckpt(b, 5120) is ring and st.find_ckpt(b, 25600) is ring  # inside the shared prefix
    assert st.find_ckpt(b, 35840) is None  # beyond the divergence / not stored
    c = ids_of(9, 50000)
    assert st.find_ckpt(c, 5120) is None  # different prompt from the first token
    # a ring is only reused if the ids before lo are IDENTICAL (one differing token before lo -> None)
    b2 = b.copy(); b2[1000] ^= 1
    assert st.find_ckpt(b2, 5120) is None and st.find_ckpt(b2, 25600) is None


# ---- P_ZC: entries at an exact n ----------------------------------------------------------------------------------------------------------
def test_zc_store_exact_caps():
    st = PP.ResidentStore(4, 307200, small="ckpt", multi=True, zc=True)
    a = ids_of(11, 13001)
    d = st.begin(a, len(a))
    assert d.end == 13001 and d.cap == 13001 and d.kind == "cold"  # computes the whole prompt
    e = st.commit(d, a, ckpt={0: 1}, ckpt_pos=d.last_start)
    assert e is not None and e.cap == 13001  # cacheable although 13001 is not a block multiple
    same = st.begin(a, len(a))
    assert same.kind == "same" and same.base == 13001  # identical prompt: nothing to compute
    st.commit(same, a)  # (the serve loop commits a 'same' request; it keeps the entry's checkpoints)
    longer = np.concatenate([a, ids_of(12, 7000)])
    d2 = st.begin(longer, len(longer))
    assert d2.kind == "resume" and d2.base == 12992  # (pfrate 12-01, P_ZC_FLOOR32 default on) 13001 is not on the 32 grid: resume at floor32 = 12,992, not a checkpoint restart
    st.abort(d2)
    os.environ["P_ZC_FLOOR32"] = "0"
    try:
        st = PP.ResidentStore(4, 307200, small="ckpt", multi=True, zc=True)  # (a fresh store: the abort above dropped the entry)
        d = st.begin(a, len(a))
        st.commit(d, a, ckpt={0: 1}, ckpt_pos=d.last_start)
        d2 = st.begin(longer, len(longer))
        assert d2.kind == "ckpt" and d2.base == d.last_start and d2.base % 32 == 0  # the old rule: restart at the tail checkpoint
        st.abort(d2)
    finally:
        os.environ.pop("P_ZC_FLOOR32")
    small_ = np.concatenate([a, ids_of(15, 900)])  # a small delta: ONE cont chunk from floor32
    st2 = PP.ResidentStore(4, 307200, small="both", multi=True, zc=True)
    d4 = st2.begin(a, len(a))
    st2.commit(d4, a, ckpt={0: 1}, ckpt_pos=d4.last_start)
    d5 = st2.begin(small_, len(small_))
    assert d5.kind == "cont" and d5.base == 12992 and d5.chunks == [(12992, len(small_), True)], (d5.kind, d5.base, d5.chunks)
    # an n on the 32 grid keeps the normal resume path
    b = ids_of(13, 20480)
    db = st.begin(b, len(b))
    st.commit(db, b)
    lb = np.concatenate([b, ids_of(14, 9000)])
    d3 = st.begin(lb, len(lb))
    assert d3.kind == "resume" and d3.base == 20480


def test_flush_keeps_in_flight_and_pinned():
    st = PP.ResidentStore(4, 1 << 20, small="ckpt", multi=True, grid_max=65536)
    a = ids_of(21, 20000)
    d = st.begin(a, len(a), 512)
    st.commit(d, a, ckpt={0: 1}, ckpt_pos=d.last_start, extra={5120: {0: 1}})
    s = ids_of(22, 20480)
    ds = st.begin(s, len(s), 512)
    st.commit(ds, s).pins = 1  # a seed base
    b = ids_of(23, 30000)
    db = st.begin(b, len(b), 512)  # in flight
    assert st.flush() == 1 and st.resident() == 1  # only A: the seed stays, B is in flight
    st.commit(db, b)
    assert st.resident() == 2 and st.find_ckpt(a, 5120) is None
    d2 = st.begin(a, len(a), 512)
    assert d2.kind == "cold"


def test_zc_store_serves_any_prompt_length():
    """pfrate 11-30 (user: every prefill on P): the no-tail store plans N = 1 .. 511 as one chunk [0, N); the classic store keeps its >= block rule"""
    st = PP.ResidentStore(4, 1 << 20, small="both", multi=True, grid_max=16384, zc=True)
    for n in (1, 16, 100, 511, 513):
        ids = ids_of(30 + n, n)
        d = st.begin(ids, n, 512)
        assert d is not None and d.kind == "cold" and d.cap == n and d.chunks == [(0, n, True)], (n, d)
        st.commit(d, ids)
    st2 = PP.ResidentStore(4, 1 << 20, small="both", multi=True, grid_max=16384)
    assert st2.begin(ids_of(1, 100), 100, 512) is None
