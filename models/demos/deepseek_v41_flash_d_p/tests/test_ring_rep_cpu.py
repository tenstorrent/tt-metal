# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (no device): PONE_P_TRACE_RING_REP (tail 12-04, post-rel8 item 4), the 1024 lane's trace B.

Below 128 query rows a chip (the 1024 lane on 32 chips) the window is the replicated "bf16" format: TtWindowCache.write puts the chunk's
last ring span from the gathered rows (WindowRing.put: slices at host offsets by the chunk's end), _window_rows masks the pad by a host
float, and book_own_write modelled only write_own's per-chip pieces, so a partial final chunk's host book was refused (tail CLASS_AB
lane cases: capture ('ring', (0, 2560, 96, 2636, None)) != three 32-row pieces): that chunk ran eager. Under the flag:
1. chunk_scalars.ring_rep(ctx, rows) == WindowRing.plan's pieces of write()'s span, for every 32-aligned start and end of a 1024 chunk
   (at most two pieces: the wrap), padded to 6 words.
2. write(): the ring pieces planned once, copied by page copies of P's words (_ring_rep_ind) or, without words, by the same pieces
   direct; rep_write records which. Flag off: put as before.
3. book_own_write: write()'s branch (the capture's calls exactly, incl. the pin as _pin_put makes it) when the cache writes through
   write(); a direct ring write, a host-float mask or a direct pin write adds a call no capture records (the book refused: baked). Flag off or an
   own-rows cache: the per-chip branch as before.
4. runners/adapter._HostBook end to end: a partial chunk's capture through write() with the words is replayable (ok), and the replay's
   bookkeeping at another end equals a fresh write() at that end; with direct rows it is refused.
5. _ring_rep_ind: None without words, with more than two pieces, or when P's named words are full (ValueError).
"""

import pytest

from models.demos.deepseek_v41_flash_d_p.tt import attention as A
from models.demos.deepseek_v41_flash_d_p.tt import chunk_scalars as CS
from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

RING, WINDOW = A.RING, A.WINDOW
CHUNK = 1024


def _ring():
    r = object.__new__(A.WindowRing)
    r.reset()
    r.copied = []
    r.copy = lambda src, pieces, r=r: r.copied.append(("copy", list(pieces)))
    r.copy_ind = lambda src, pieces, r=r: r.copied.append(("ind", list(pieces)))
    r.put = lambda *a, r=r: (r.plan(*a[1:]), r.copied.append(("put", a[1:])))
    return r


class _Geo:
    chunk, n, q_rows = CHUNK, 32, CHUNK // 32


def _cache(pin=None):
    c = object.__new__(A.TtWindowCache)
    c.geo, c.max_seq, c.mesh = _Geo(), 1 << 20, object()
    c.ring, c.pin, c.pin_at = _ring(), pin, None
    c._tail = c._tail_blocks = None
    c.rep_write = c.rep_mask = c.rep_pin = None
    c.history, c.rtail_end, c.snap_cap = False, None, None
    c._before_ring_write = lambda start: None
    return c


def _ends():
    for start in range(0, 3 * RING + CHUNK, 32):
        for end in range(start + 1, start + CHUNK + 1, 7):
            yield start, end
        yield start, start + CHUNK


def test_ring_rep_matches_plan():
    n2 = 0
    for start, end in _ends():
        lo, hi = A.TtWindowCache._ring_span(start, end)
        pieces = _ring().plan(lo - start, lo, hi - lo, end, None)
        assert 1 <= len(pieces) <= 2, (start, end, pieces)
        n2 += len(pieces) == 2
        flat = [v for p in pieces for v in p]
        assert CS.ring_rep({"start": start, "end": end}, CHUNK) == flat + [0] * (6 - len(flat)), (start, end)
    assert n2 > 0  # (the wrap is covered)


@pytest.fixture
def ind(monkeypatch):
    """_ring_rep_ind as the words would give it: the pieces themselves as stand-in Ind tuples, or None (no words)"""
    state = {"words": True}

    def fake(mesh, rows, pieces):
        assert rows == CHUNK
        if not state["words"]:
            return None
        vals = [("ind", v) for p in pieces for v in p] + [("ind", 0)] * (6 - 3 * len(pieces))
        return [tuple(vals[3 * j : 3 * j + 3]) for j in range(2)]

    monkeypatch.setattr(A, "_ring_rep_ind", fake)
    return state


def test_write_flag_off_unchanged(monkeypatch, ind):
    monkeypatch.delenv("PONE_P_TRACE_RING_REP", raising=False)
    c = _cache()
    c.write(None, 2560, 2636)
    lo, hi = A.TtWindowCache._ring_span(2560, 2636)
    assert c.ring.copied == [("put", (lo - 2560, lo, hi - lo, 2636, None))] and c.rep_write == "direct"


@pytest.mark.parametrize("words", [True, False])
def test_write_flag_on(monkeypatch, ind, words):
    monkeypatch.setenv("PONE_P_TRACE_RING_REP", "1")
    ind["words"] = words
    c = _cache()
    planned = []
    plan0 = c.ring.plan
    c.ring.plan = lambda *a: (planned.append(a), plan0(*a))[1]
    c.write(None, 2560, 2636)
    lo, hi = A.TtWindowCache._ring_span(2560, 2636)
    assert planned == [(lo - 2560, lo, hi - lo, 2636, None)]  # (planned once: the book compares exactly this)
    kind, pieces = c.ring.copied[0]
    assert len(c.ring.copied) == 1 and kind == ("ind" if words else "copy")
    assert c.rep_write == ("ind" if words else "direct")


def _book_calls(c, start, end):
    return c.book_own_write(start, end)


@pytest.mark.parametrize("mask", ["ind", "none", "host"])
def test_book_replicated_branch(monkeypatch, ind, mask):
    monkeypatch.setenv("PONE_P_TRACE_RING_REP", "1")
    c = _cache()
    c.write(None, 2560, 2636)
    c.rep_mask = mask
    lo, hi = A.TtWindowCache._ring_span(2560, 2636)
    calls = _book_calls(c, 2560, 2636)
    assert calls[0] == ("ring", (lo - 2560, lo, hi - lo, 2636, None))
    if mask == "host":
        assert calls[-1][0] == "rep_direct" and len(calls) == 2
    else:
        assert calls == [("ring", (lo - 2560, lo, hi - lo, 2636, None))]


def test_book_direct_write_refused_and_flag_off_per_chip(monkeypatch, ind):
    monkeypatch.setenv("PONE_P_TRACE_RING_REP", "1")
    ind["words"] = False
    c = _cache()
    c.write(None, 2560, 2636)
    c.rep_mask = "ind"
    assert _book_calls(c, 2560, 2636)[-1][0] == "rep_direct"
    monkeypatch.delenv("PONE_P_TRACE_RING_REP")
    calls = _book_calls(c, 2560, 2636)  # (flag off: write_own's per-chip pieces, as before: the capture's call differs)
    assert all(a[-1] is not None for _, a in calls) and len(calls) == 3
    c.rep_write = None  # (an own-rows cache, flag on: the per-chip branch too)
    monkeypatch.setenv("PONE_P_TRACE_RING_REP", "1")
    assert all(a[-1] is not None for _, a in _book_calls(c, 2560, 2636))


def test_book_pin_as_pin_put(monkeypatch, ind):
    monkeypatch.setenv("PONE_P_TRACE_RING_REP", "1")
    pin = _ring()
    c = _cache(pin=pin)
    c.pin_at = 4096
    calls_seen = []
    put0 = c._pin_put

    def pin_put(src, row0, p0, n, valid, owner):
        a = max(p0, c.pin_at - WINDOW, 0)
        b = min(p0 + n, c.pin_at, -(-int(valid) // 32) * 32)
        if a < b:
            calls_seen.append(("pin", (row0 + a - p0, a, b - a, valid, owner)))
        return put0(src, row0, p0, n, valid, owner)

    c._pin_put = pin_put
    c.write(None, 3072, 3990)
    c.rep_mask = "ind"
    assert c.rep_pin == "direct"  # (the pin's rows written by _pin_put's host-offset slices: baked)
    calls = _book_calls(c, 3072, 3990)
    assert calls[1:-1] == calls_seen and calls_seen  # (the pin's call exactly as _pin_put made it)
    assert calls[-1][0] == "rep_direct"  # (a direct pin write: the book refused)
    c.rep_pin = "ind"  # (PONE_P_TRACE_PIN's indirect pin copies: replayable)
    assert _book_calls(c, 3072, 3990)[1:] == calls_seen


class _St:
    def __init__(self, caches):
        self.window, self.compress = dict(caches), {}


@pytest.mark.parametrize("words", [True, False])
def test_hostbook_end_to_end(monkeypatch, ind, words):
    monkeypatch.setenv("PONE_P_TRACE_RING_REP", "1")
    ind["words"] = words
    c = _cache()
    st = _St({0: c})
    s0, e0 = 2560, 2636
    book = AD._HostBook(st, [0], s0, e0, partial=True)
    c.rep_mask = "ind"
    c.write(None, s0, e0)
    book.stop()
    assert book.ok is words, book.why
    if not words:
        return
    # (a replay at another start / end of the class: apply's bookkeeping == a fresh write() there)
    s1, e1 = s0 + 3072, s0 + 3072 + 300
    c2 = _cache()
    c2.rep_mask = "ind"
    c2.write(None, s1, e1)
    st.window[0].ring.reset()
    model = type("M", (), {"_kpf_start": s1})()
    book.apply(model, st, s1, e1)
    assert (c.ring.pos, c.ring.vend, c.ring.own) == (c2.ring.pos, c2.ring.vend, c2.ring.own)
    assert c.ring.end == c2.ring.end == e1


def test_ring_rep_ind(monkeypatch):
    got = {}

    def iv(mesh, name, fn, vals):
        got.update(name=name, vals=list(vals), fn=fn)
        return [("I", k) for k in range(len(vals))]

    monkeypatch.setattr(CS, "indirect_values", iv)
    out = A._ring_rep_ind(object(), CHUNK, [(0, 64, 128), (128, 0, 32)])
    assert got["name"] == f"ring_rep@{CHUNK}" and got["vals"] == [0, 64, 128, 128, 0, 32]
    assert out == [(("I", 0), ("I", 1), ("I", 2)), (("I", 3), ("I", 4), ("I", 5))]
    assert got["fn"]({"start": 0, "end": 1024}) == CS.ring_rep({"start": 0, "end": 1024}, CHUNK)
    A._ring_rep_ind(object(), CHUNK, [(0, 64, 96)])
    assert got["vals"] == [0, 64, 96, 0, 0, 0]
    assert A._ring_rep_ind(object(), CHUNK, [(0, 0, 32)] * 3) is None  # (more than two pieces: direct)
    monkeypatch.setattr(CS, "indirect_values", lambda *a: None)
    assert A._ring_rep_ind(object(), CHUNK, [(0, 64, 96)]) is None

    def full(*a):
        raise ValueError("chunk words: do not fit")

    monkeypatch.setattr(CS, "indirect_values", full)
    assert A._ring_rep_ind(object(), CHUNK, [(0, 64, 96)]) is None
