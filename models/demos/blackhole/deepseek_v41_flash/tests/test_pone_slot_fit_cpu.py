# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pone G0 (CPU, no device): an APC resume never plans a P chunk past P's slot.

P pads every chunk to its size, and the d_p adapter refuses a chunk [lo, lo + size) that ends past max_seq_len (P7_P_MAXSEQ, 1,044,480). A cold
plan starts on the 5120 grid from 0, so its last chunk ends at or before the slot end; a resume starts at an APC hit on the 512 grid, and its last
chunk can end past it (b8 needle repeat: n 1,044,224, hit 1,043,968 -> one 1024-lane chunk [1,043,968, 1,044,992) -> engine dead). The index
plans only hits whose chunk plan fits (BlockIndex.hit_fits = pone_driver.resume_fits, set by PoneApc), so the plugin learns the capped hit.

Checked here: the exact case on a stored 1,044,224-token prefix (dense and sparse halo records), through the index and the plugin hook; a sweep
over (n, available hit) near and far from the slot end for the lane / main / all-sizes plans, zone split and resume align on / off, a plugin with
and without the align key, text and image requests: every planned hit is the largest fitting grid point, unchanged far from the end, and the
chunks PPrefill really runs for it (a recording backend) equal resume_chunks and fit; place's own-blocks resume below vLLM's start (P's first
piece [hit, end), the plugin's pieces from end; the main size's fit); the wire's own refusal; rel7's index without hit_fits unchanged.

    PYTHONPATH=<stub ttnn dir>:<tree> python -m pytest --noconftest -p no:cacheprovider -q tests/test_pone_slot_fit_cpu.py
"""

import types

import numpy as np
import pytest

from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged as AP
from models.demos.blackhole.deepseek_v41_flash.tt import p_apc as PA
from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT
from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD

C = 5120  # P's main chunk = the plugin's step
G = 512  # the APC grid (p_apc.GRID)
MARGIN = 128  # PoneApc's index margin
M_REL8 = 1_044_480  # P7_P_MAXSEQ of rel8 (204 x 5120)
N_NEEDLE = 1_044_224  # the b8 needle prompt

ENV_KEYS = (
    "DSV41_PONE", "DSV41_PONE_LANE", "DSV41_PONE_LANE_MAX", "DSV41_PONE_SIZES", "DSV41_PONE_CHUNK", "PONE_RESUME_ALIGN", "PONE_TAIL_STAIR",
    "PONE_TAIL_R", "P7_P_MAXSEQ",
)  # fmt: skip

# (lane mode -> DSV41_PONE_SIZES, DSV41_PONE_LANE): rel8's lane, Phase A's main size only, every legal size without the lane
LANES = {"lane": ("1024,5120", "1"), "main": ("5120", "0"), "all": ("1024,2048,3072,4096,5120", "0")}
# (split, align, plugin takes the align key)
PIECING = [(s, a, p) for s in (True, False) for a in (True, False) for p in ((True, False) if s and a else (True,))]


@pytest.fixture
def env(monkeypatch):
    for k in ENV_KEYS:
        monkeypatch.delenv(k, raising=False)
    return monkeypatch


def _config(env, lane="lane", split=True, align=True, plugin_aligns=True, max_seq=M_REL8):
    sizes, on = LANES[lane]
    env.setenv("DSV41_PONE_SIZES", sizes)
    env.setenv("DSV41_PONE_LANE", on)
    env.setenv("DSV41_PONE_CHUNK", str(C))
    env.setenv("PONE_TAIL_STAIR", "split" if split else "off")
    env.setenv("PONE_RESUME_ALIGN", "1" if align else "0")
    env.setenv("P7_P_MAXSEQ", str(max_seq))
    env.setattr(PD, "_plugin_aligns", lambda: bool(plugin_aligns))
    return PD.PCapacity.from_env()


def _tokens(n, seed=7):
    return np.random.default_rng(seed).integers(1, 100000, size=n, dtype=np.int64)


def _index(rows=1, pages=8400, halo_a=2100, halo_b=64, keys=2100, zone=0, fits=True):
    idx = AP.BlockIndex(
        rows=rows, users_per_row=2, pages_per_row=pages, chunk=G, page=128, halo_a=halo_a, halo_b=halo_b, key_slots=keys, zone=zone,
        margin=MARGIN, ttl_s=1e9,
    )  # fmt: skip
    if fits:
        idx.hit_fits = PD.resume_fits  # (what PoneApc does)
    return idx


def _store(idx, t, halo_at):
    """publish the prompt ``t`` cold (P's chunk ends decide the halo records: ``halo_at(s)`` for the block ending at s)"""
    e, rid = len(t), "cold"
    assert idx.bind(rid, 0, user=idx.free_users(0)[0]) is not None
    idx.restored(rid)
    idx.page_table(rid, e)
    for st in range(0, e // G * G, G):
        cp = idx.begin_chunk(rid, st, st + G, t, e, halo=halo_at(st + G))
        if cp is not None:
            assert idx.finish_chunk(cp)
    idx.release(rid)


def _plan(idx, rid, t, n, max_hit=None, image=False, fits=None):
    p = idx.plan_hit(rid, t[:n], n, max_hit=max_hit, spans=[(0, 1)] if image else None, fits=fits)
    idx.cancel(rid)
    return int(p.hit_tokens)


def _plugin_end(pos, n, split, align_key):
    """the plugin's piece end (scheduler._cut_at_zone over one step), from its capability: zone cut only with split, align only with its key"""
    end = min(pos + C, n)
    if end >= n or not split:
        return end
    return PT.piece_end(pos, end, n, C, split=True, align=align_key)


class _Rec:
    """PBackend that records the chunks PPrefill hands it"""

    def __init__(self):
        self.chunks = []

    def begin(self, user, rid, start, total, nocommit, **kw):
        return start

    def chunk(self, user, tokens, lo, hi, size, final, vis, want_logits):
        self.chunks.append((lo, hi, size))
        return len(self.chunks)

    def wait(self, ev):
        pass

    def first(self, users, want_logits):
        return {u: (0, None) for u in users}

    def drop(self, user):
        pass


def _served(cap, h, n, split, align_key, image=False, first_end=None):
    """the chunks PPrefill runs for a request begun at ``h``: the plugin's pieces (P's first piece [h, first_end) when given), one step each"""
    be = _Rec()
    pp = PD.PPrefill(be, cap, log=lambda *a: None, chunk_vis=lambda *a: None)
    lo = h
    hi = first_end if first_end is not None else _plugin_end(h, n, split, align_key)
    while True:
        pp.run([(0, None, lo, hi)], {0: n}, {0: hi >= n}, {0: "r"}, {0: None} if image else None)
        if hi >= n:
            return be.chunks
        lo, hi = hi, _plugin_end(hi, n, split, align_key)


# ---- the b8 needle repeat ----------------------------------------------------------------------------------------------------------------------------------------------


def test_needle_repeat_hit_is_capped_to_fit(env):
    """rel8's flags (lane 1024/5120, split, align), m 1,044,480, n 1,044,224, every block recorded: the lookup plans 1,043,968 without the fit
    (its 1024-lane chunk ends at 1,044,992: the crash) and 1,043,456 with it ([1,043,456, 1,044,224) as 1024 ends at the slot end); the hook
    hands the plugin the capped hit; PPrefill's chunks from it fit"""
    cap = _config(env)
    t = _tokens(N_NEEDLE)
    idx = _index(rows=4, pages=8400, halo_a=2100, keys=2100, zone=3072, fits=False)
    _store(idx, t, lambda s: True)

    assert _plan(idx, "rel7", t, N_NEEDLE, max_hit=N_NEEDLE - 1) == 1_043_968
    assert [tuple(c) for c in PD.resume_chunks(1_043_968, N_NEEDLE, cap=cap)] == [(1_043_968, N_NEEDLE, 1024)]
    assert not PD.resume_fits(1_043_968, N_NEEDLE)

    idx.hit_fits = PD.resume_fits
    idx.diag = True
    assert _plan(idx, "rep", t, N_NEEDLE, max_hit=N_NEEDLE - 1) == 1_043_456
    assert idx.counters["slot_cap"] == 1 and idx.counters["slot_cap_tokens"] == 512
    line = PA.lookup_line(idx.last_diag)
    assert " reason=slot " in line and " slot=512 " in line and " halo_b=0 " in line, line
    hit, row = AP.ApcPagedHook(idx).plan_hit("hook", t, N_NEEDLE, max_hit=N_NEEDLE - 1)
    assert (hit, row) == (1_043_456, 0)
    idx.cancel("hook")
    got = _served(cap, hit, N_NEEDLE, split=True, align_key=True)
    assert got == [(1_043_456, N_NEEDLE, 1024)] and got[-1][0] + got[-1][2] == M_REL8
    # an image request runs at the main size: 1,043,456 + 5120 is past the slot, the deepest fitting record is the last 5120-grid one
    assert _plan(idx, "img", t, N_NEEDLE, max_hit=N_NEEDLE - 1, image=True) == 1_039_360
    assert _served(cap, 1_039_360, N_NEEDLE, True, True, image=True) == [(1_039_360, N_NEEDLE, 5120)]


def test_needle_repeat_sparse_records(env):
    """the served record layout (halo A only at P's chunk ends: every one up to 65536 (dense head), then one each 32768+ tokens; the tip by
    tap): the tip 1,043,968 does not fit, the deepest chunk-end record before it does"""
    cap = _config(env)
    t = _tokens(N_NEEDLE)
    rec, last = {N_NEEDLE // G * G}, 0
    for s in range(C, N_NEEDLE, C):
        if s <= 65536 or s - last >= 32768:
            rec.add(s)
            last = s
    idx = _index(rows=4, pages=8400, halo_a=256, keys=2100, zone=3072)
    _store(idx, t, lambda s: s in rec)
    want = max(s for s in rec if s <= N_NEEDLE - MARGIN and PD.resume_fits(s, N_NEEDLE))
    assert want == 1_029_120 and max(rec) == 1_043_968
    assert _plan(idx, "rep", t, N_NEEDLE, max_hit=N_NEEDLE - 1) == want
    assert all(lo + size <= M_REL8 for lo, _, size in _served(cap, want, N_NEEDLE, True, True))


# ---- the sweep ---------------------------------------------------------------------------------------------------------------------------------------------------------

M_S = 16 * C  # a smaller slot keeps the sweep cheap (the rule depends on m - n and the grids, not on m)


@pytest.fixture(scope="module")
def stored():
    """one prompt of M_S tokens published with a halo A record at every block (zone 0: no hit needs a halo B)"""
    t = _tokens(M_S, seed=11)
    idx = _index(rows=1, pages=M_S // 128 + 64, halo_a=M_S // G + 8, keys=M_S // G + 8)
    _store(idx, t, lambda s: True)
    return t, idx


def _ns():
    near = list(range(M_S - 2 * C - 300, M_S + 1, 384)) + [M_S - 1, M_S - 128, M_S - 256, M_S - C, M_S - C + 1]
    return sorted(set(near)) + [3000, 20000, 40960 + 700, M_S - 3 * C]


@pytest.mark.parametrize("image", [False, True])
@pytest.mark.parametrize("split,align,plugin_aligns", PIECING)
@pytest.mark.parametrize("lane", list(LANES))
def test_every_planned_hit_fits_and_is_the_largest_fitting(env, stored, lane, split, align, plugin_aligns, image):
    cap = _config(env, lane, split, align, plugin_aligns, max_seq=M_S)
    t, idx = stored
    idx.hit_fits = PD.resume_fits
    align_key = split and align and plugin_aligns
    capped = unchanged = 0
    served = {}
    for n in _ns():
        top = (n - MARGIN) // G * G
        fit = [g for g in range(G, top + 1, G) if PD.resume_fits(g, n, image)]
        for a in sorted(set(range(max(G, top - 3 * C), top + 1, G)) | {G, C, 2 * C + G}):
            want = max((g for g in fit if g <= min(a, top)), default=0)
            got = _plan(idx, f"r{n}-{a}", t, n, max_hit=a, image=image)
            assert got == want, (n, a, got, want)
            if n - 1 + C <= M_S:  # (far from the slot end: the hit is the plain lookup's)
                assert got == min(a, top) // G * G, (n, a)
                unchanged += 1
            capped += got < min(a, top) // G * G
            if got and (got, n) not in served:
                served[(got, n)] = ch = _served(cap, got, n, split, align_key, image)
                assert ch == [tuple(c) for c in PD.resume_chunks(got, n, image)], (got, n)
                assert all(lo + size <= M_S for lo, _, size in ch), (got, n, ch)
    assert capped > 0 and unchanged > 0


@pytest.mark.parametrize("lane", ["lane", "main"])
@pytest.mark.parametrize("split,align,plugin_aligns", PIECING)
def test_unfit_hits_overrun_in_the_wire(env, lane, split, align, plugin_aligns):
    """the rule is not vacuous: a grid hit it refuses really gets a chunk past the slot from PPrefill's plan"""
    cap = _config(env, lane, split, align, plugin_aligns, max_seq=M_S)
    align_key = split and align and plugin_aligns
    bad = 0
    for n in range(M_S - 2 * C, M_S + 1, 256):
        for g in range(max(G, n - 3 * C) // G * G, (n - MARGIN) // G * G + 1, G):
            if not PD.resume_fits(g, n):
                bad += 1
                assert any(lo + size > M_S for lo, _, size in _served(cap, g, n, split, align_key)), (g, n)
    assert bad > 0


@pytest.fixture(scope="module")
def stored_sparse():
    """the same size of prompt with a record at every third block only: an own-blocks record is usually below vLLM's start"""
    t = _tokens(M_S, seed=13)
    idx = _index(rows=1, pages=M_S // 128 + 64, halo_a=M_S // G + 8, keys=M_S // G + 8)
    _store(idx, t, lambda s: (s // G) % 3 == 0)
    return t, idx


@pytest.mark.parametrize("image", [False, True])
@pytest.mark.parametrize("split,align,plugin_aligns", PIECING)
@pytest.mark.parametrize("lane", ["lane", "main"])
def test_own_blocks_resume_below_the_plugin_start(env, stored_sparse, lane, split, align, plugin_aligns, image):
    """place's resume from the request's own records at or below vLLM's start st (a lost reservation): the hit is the deepest record that
    fits at the main size (the lookup does not know the request's images), and the chunks P really runs from it for a text or an image
    request (its first piece [hit, end), then the plugin's pieces from end, st's grid) fit"""
    cap = _config(env, lane, split, align, plugin_aligns, max_seq=M_S)
    t, idx = stored_sparse
    idx.hit_fits = PD.resume_fits
    align_key = split and align and plugin_aligns
    gen = types.SimpleNamespace(paged=types.SimpleNamespace(idx=idx), slots=types.SimpleNamespace(live=set()))
    seen = below = 0
    done = set()
    for n in range(M_S - 3 * C, M_S + 1, 1280):
        lo_st = max(G, n - 4 * C) // G * G
        fit = [g for g in range(3 * G, (n - MARGIN) // G * G + 1, 3 * G) if PD.resume_fits(g, n, image=True)]
        for st in range(lo_st, (n - MARGIN) // G * G + 1, G):
            if not PD.resume_fits(st, n, image):
                continue  # (vLLM's start is a hit the plugin got: it fits)
            end = _plugin_end(st, n, split, align_key)
            rr = PD._resume_from_own_blocks(gen, 0, "own", t[:n], n, st)
            idx.cancel("own")
            got = 0 if rr is None else rr[1]
            want = max((g for g in fit if g <= st), default=0)
            assert got == want, (n, st, got, want)
            if got and (got, n, end) not in done:
                done.add((got, n, end))
                ch = _served(cap, got, n, split, align_key, image, first_end=end)
                assert all(lo + size <= M_S for lo, _, size in ch), (n, st, got, end, ch)
                seen += 1
                below += got < st
    assert seen > 50 and below > 0


# ---- the wire, rel7 ----------------------------------------------------------------------------------------------------------------------------------------------------


def test_wire_refuses_a_chunk_past_the_slot_by_name(env, expect_error):
    """a chunk that would end past P's slot raises a ValueError naming the start, the size and the slot, before any device work"""
    from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as PW

    r = types.SimpleNamespace(rid="needle", pos=1_043_968, size=1024, total=N_NEEDLE, start=1_043_968)
    be = types.SimpleNamespace(
        tt=None, parked={}, req={6: r}, csize=C, sizes=(1024, C),
        p=types.SimpleNamespace(runtime=types.SimpleNamespace(config=types.SimpleNamespace(max_seq_len=M_REL8))),
    )  # fmt: skip
    with expect_error(ValueError, r"needs rows up to 1044992, past P's slot of 1044480"):
        PW.PoneBackend.chunk(be, 6, None, 1_043_968, N_NEEDLE, 1024, True, None, False)


def test_rel7_index_without_hit_fits_is_unchanged(env):
    """no hit_fits (rel7's PagedApc): the deepest valid record, whatever the slot (the same plan as before, no slot counters)"""
    _config(env, max_seq=M_S)
    t = _tokens(M_S, seed=17)
    idx = _index(rows=1, pages=M_S // 128 + 64, halo_a=M_S // G + 8, keys=M_S // G + 8, fits=False)
    _store(idx, t, lambda s: True)
    for n in (M_S - 256, M_S - 1000, 30000):
        assert _plan(idx, f"r{n}", t, n) == (n - MARGIN) // G * G
    assert idx.counters["slot_cap"] == 0
