# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (no device): DSV41_RFP2_FINAL_SIZES=3072, the 3072 finals' host books replayable.

sz_b8 [M .44]: all 18 keys at 3072 were captured, but every partial 3072 final ran eager ("host book not replayable": the capture's
plan calls lack book_own_write's ("rep_direct", ("direct", "ind"))). P's named words (chunk_scalars, words 8-31) hold exactly the served
set: carry_slots 2 + ring_pieces@160 12 + snap_codes@160 2 + snap_codes@32 2 + ring_rep@1024 6 = 24. So ring_rep@3072 did not fit,
_ring_rep_ind returned None, the 3072 ring write went direct and the book was refused. With the flag, the replicated-format sizes (1024,
3072) share one ring_rep and one snap_codes set, filled at begin_chunk from the running chunk's size.

1. The word budget: the served names plus 3072's overflow per size (the device failure), and fit in 24 shared.
2. The shared words hold each running size's values, so _ring_rep_ind gives indirect pieces at 1024 and at 3072, chunk after chunk.
3. A 3072 partial final end to end (cold, hit and +pin-free classes): the capture's host book is ok, and a replay at another start / end
   of the class (after a 1024 lane chunk in between) leaves the same ring bookkeeping as an eager write there. The words the trace's page
   copies read are the eager write's pieces. Flag off: the same capture is refused (as on device).
"""

import sys
import types

import pytest

S3, LANE = 3072, 1024


@pytest.fixture
def mods(monkeypatch):
    """attention imports ttnn.bringup (not built on a CPU host): a stand-in for that one name while this test imports it"""
    import ttnn

    try:
        import ttnn.bringup.grouped_matmul_ttnn  # noqa: F401
    except ImportError:
        b, g = types.ModuleType("ttnn.bringup"), types.ModuleType("ttnn.bringup.grouped_matmul_ttnn")
        g.supported = lambda *a, **k: False
        g.__getattr__ = lambda name: (lambda *a, **k: 1)  # (any other name attention imports: max_row_split, ...)
        b.grouped_matmul_ttnn = g
        monkeypatch.setitem(sys.modules, "ttnn.bringup", b)
        monkeypatch.setitem(sys.modules, "ttnn.bringup.grouped_matmul_ttnn", g)
        monkeypatch.setattr(ttnn, "bringup", b, raising=False)
    from models.demos.deepseek_v41_flash_d_p.tt import attention as A
    from models.demos.deepseek_v41_flash_d_p.tt import chunk_scalars as CS
    from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

    for k in ("PONE_P_TRACE", "PONE_P_IND_FABRIC", "PONE_P_TRACE_RING_REP"):
        monkeypatch.setenv(k, "1")
    monkeypatch.delenv("PONE_P_TRACE_PIN", raising=False)
    monkeypatch.delenv("DSV41_RFP2_FINAL_SIZES", raising=False)
    return A, CS, AD


def _cs(CS, mesh):
    """a ChunkScalars without the device: the named ranges and begin_chunk's word fill as P's, the table write kept on the host"""
    cs = object.__new__(CS.ChunkScalars)
    cs.mesh, cs._one, cs._f32, cs._ext, cs._store_fn = mesh, {}, {}, {}, None
    cs._ext_next = [lo for lo, _ in CS._RANGES]
    cs.words, cs.ctx, cs.frozen = [0] * CS.WORDS, None, False
    cs._cache_switch = lambda: None
    cs.write_words = lambda w: setattr(cs, "words", [int(v) for v in w]) or cs.words
    CS._BY_MESH[id(mesh)] = cs
    return cs


def _served_names(A, CS, cs):
    """the named words a served boot declares (5120 owned + the 1024 lane), in their order"""
    cs.words_for("carry_slots", 2, CS.carry_slots)
    cs.words_for("ring_pieces@160", 12, lambda c: CS.ring_pieces(c, 160, 32))
    for q, own in ((160, True), (32, False)):
        name, fn = A.snap_codes_words(q, 64, own)
        cs.words_for(name, 2, fn)
    name, fn = A.ring_rep_words(LANE)
    cs.words_for(name, 6, fn)


def test_named_word_budget(mods, monkeypatch):
    A, CS, AD = mods
    cs = _cs(CS, object())
    _served_names(A, CS, cs)
    assert cs._ext_next == [CS.STORE_FIRST]  # (the served set fills P's 24 words exactly)
    name, fn = A.ring_rep_words(S3)
    try:  # (sz_b8's failure: no room for ring_rep@3072)
        cs.words_for(name, 6, fn)
    except ValueError as e:
        assert "do not fit" in str(e)
    else:
        raise AssertionError("ring_rep@3072 fit the served words")
    monkeypatch.setenv("DSV41_RFP2_FINAL_SIZES", "3072")
    cs = _cs(CS, object())
    _served_names(A, CS, cs)
    for rows, q in ((S3, 96), (LANE, 32)):
        name, fn = A.ring_rep_words(rows)
        assert cs.words_for(name, 6, fn) == cs._ext["ring_rep"][0]
        name, fn = A.snap_codes_words(q, 64, False)
        assert cs.words_for(name, 2, fn) == cs._ext["snap_codes@rep"][0]
    assert cs._ext_next == [CS.STORE_FIRST] and A.snap_codes_words(160, 64, True)[0] == "snap_codes@160"
    ctx = {"start": 3072, "end": 5000}  # (the snapshot codes of a replicated size do not depend on q_rows)
    assert CS.snap_codes(ctx, 32, 64, False) == CS.snap_codes(ctx, 96, 64, False)


class _Geo:
    def __init__(self, chunk):
        self.chunk, self.n, self.q_rows = chunk, 32, chunk // 32


def _ring(A):
    r = object.__new__(A.WindowRing)
    r.reset()
    r.copied = []
    r.copy = lambda src, pieces, r=r: r.copied.append(("copy", list(pieces)))
    r.copy_ind = lambda src, pieces, r=r: r.copied.append(("ind", list(pieces)))
    r.put = lambda *a, r=r: (r.plan(*a[1:]), r.copied.append(("put", a[1:])))
    return r


def _cache(A, mesh, chunk):
    c = object.__new__(A.TtWindowCache)
    c.geo, c.max_seq, c.mesh = _Geo(chunk), 1 << 20, mesh
    c.ring, c.pin, c.pin_at = _ring(A), None, None
    c._tail = c._tail_blocks = None
    c.rep_write = c.rep_mask = c.rep_pin = None
    c.history, c.rtail_end, c.snap_cap = False, None, None
    c._before_ring_write = lambda start: None
    return c


def _chunk(cs, c, start, end):
    """one eager chunk's host half + window write: begin_chunk at its own size, then write() (the mask by the device threshold)"""
    cs.begin_chunk(start, c.geo.chunk, end=end)
    c.rep_mask = "ind"
    c.write(None, start, end)


def _resolved(cs, ind_pieces):
    """the words the trace's page copies read for Ind pieces"""
    return [tuple(cs.words[i.word] for i in p) for p in ind_pieces]


# (the 3072 finals of the key plan: cold 2560 (zone_p_cold), hits at 1024 / 2048 / 3072 with suffix 2048 (zone_p@q), each replayed at
#  another start / end of its class (start mod 3072 and mod 192 kept))
CASES = [(0, 2560, 0, 2000), (1024, 3072, 4096, 6000), (2048, 4096, 5120, 7000), (3072, 5120, 6144, 9000)]


@pytest.mark.parametrize("s0,e0,s1,e1", CASES)
def test_3072_final_replays_like_eager(mods, monkeypatch, s0, e0, s1, e1):
    A, CS, AD = mods
    monkeypatch.setenv("DSV41_RFP2_FINAL_SIZES", "3072")
    mesh = object()
    cs = _cs(CS, mesh)
    _served_names(A, CS, cs)
    c, lane = _cache(A, mesh, S3), _cache(A, mesh, LANE)
    st = type("St", (), {})()
    st.window, st.compress = {0: c}, {}
    cs.begin_chunk(s0, S3, end=e0)
    book = AD._HostBook(st, [0], s0, e0, partial=e0 < s0 + S3)
    c.rep_mask = "ind"
    c.write(None, s0, e0)
    book.stop()
    assert book.ok, book.why
    assert c.rep_write == "ind" and c.ring.copied[-1][0] == "ind"
    _chunk(cs, lane, 7168, 7900)  # (a lane chunk in between: the shared words now hold its values)
    assert lane.rep_write == "ind" and _resolved(cs, lane.ring.copied[-1][1])[0][2] > 0
    # (the replay: host half at (s1, e1), the trace's copies read the words; the book's bookkeeping applied)
    cs.begin_chunk(s1, S3, end=e1)
    traced = _resolved(cs, c.ring.copied[-1][1])
    model = type("M", (), {"_kpf_start": s1})()
    book.apply(model, st, s1, e1)
    eager = _cache(A, object(), S3)
    lo, hi = A.TtWindowCache._ring_span(s1, e1)
    eager_pieces = eager.ring.plan(lo - s1, lo, hi - lo, e1, None)
    eager2 = _cache(A, mesh, S3)
    _chunk(cs, eager2, s1, e1)
    assert [p for p in traced if p[2]] == [tuple(p) for p in eager_pieces]  # (the trace copies the eager write's rows)
    assert (c.ring.pos, c.ring.vend, c.ring.own, c.ring.end) == (
        eager2.ring.pos,
        eager2.ring.vend,
        eager2.ring.own,
        eager2.ring.end,
    )


def test_flag_off_3072_book_refused(mods):
    """the device failure, reproduced: per-size words, the served 24 taken, a 3072 partial final's ring write is direct, its book refused"""
    A, CS, AD = mods
    mesh = object()
    cs = _cs(CS, mesh)
    _served_names(A, CS, cs)
    c = _cache(A, mesh, S3)
    st = type("St", (), {})()
    st.window, st.compress = {0: c}, {}
    cs.begin_chunk(1024, S3, end=3072)
    book = AD._HostBook(st, [0], 1024, 3072, partial=True)
    c.rep_mask = "ind"
    c.write(None, 1024, 3072)
    book.stop()
    assert c.rep_write == "direct" and not book.ok and "rep_direct" in book.why
