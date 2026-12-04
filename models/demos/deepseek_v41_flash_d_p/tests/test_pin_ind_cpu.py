# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (no ttnn): pone perf-trace post-rel8 item 2, the window pin written by indirect copies (tt/pin_ind.py, PONE_P_TRACE_PIN=1): the
pieces, the table words, the "+pin" key, and the host book recomputing the pin's bookkeeping at a replay's own pin position."""

import types

import pytest

from models.demos.deepseek_v41_flash_d_p.tt import pin_ind as PI

GEOS = {
    5120: (160, 32, True),
    1024: (32, 32, False),
    2048: (64, 32, False),
    3072: (96, 32, False),
}  # chunk: (q_rows, n, owned path)


def _cover(start, end, pin_at, q_rows, n, owned):
    """the positions the pieces write, from their (src row, pin row, rows) and the call each belongs to"""
    got = []
    calls = [(start + q * q_rows, q_rows) for q in range(n)] if owned else [(start, q_rows * n)]
    ps = PI.pieces(start, end, pin_at, q_rows, n, owned)
    it = iter(ps)
    for p0, rows in calls:
        a = max(p0, pin_at - 128, 0)
        b = min(p0 + rows, pin_at, -(-end // 32) * 32)
        while a < b:
            r, slot, take = next(it)
            assert r == a - p0 and slot == a % 192 and 0 < take <= 192 - slot and r + take <= rows
            got += list(range(a, a + take))
            a += take
    assert next(it, None) is None
    return got


@pytest.mark.parametrize("chunk", sorted(GEOS))
def test_pieces_cover_the_pin_span_and_fit(chunk):
    q_rows, n, owned = GEOS[chunk]
    M = 1 << 20
    cases = 0
    for k in (0, 1, 3, 7):
        start = k * chunk
        for tip in range(
            start - 512, start + chunk + 513, 32
        ):  # (the APC tip: a multiple of 512 in practice; every 32 here)
            for end in (start + chunk, start + chunk - 100, start + 300, min(start + chunk, max(start + 32, tip + 64))):
                if not start < end <= start + chunk or tip <= 0:
                    continue
                ps = PI.pieces(start, end, tip, q_rows, n, owned)
                assert len(ps) <= PI.PIECES, (chunk, start, end, tip, ps)
                a, b = PI.span(start, end, tip, chunk)
                assert _cover(start, end, tip, q_rows, n, owned) == list(range(a, b)) if a < b else ps == []
                assert PI.writes(start, end, tip, chunk) == (a < b)
                cases += 1
    pa = M - chunk  # (the pulled-back pin)
    for start in (pa - chunk, pa - 2 * chunk):
        for end in (start + chunk, start + chunk - 64):
            ps = PI.pieces(start, end, pa, q_rows, n, owned)
            assert len(ps) <= PI.PIECES
    assert cases > 100


def test_table_words_layout():
    w = PI.words(
        10240,
        13640,
        12800,
        160,
        32,
    )
    own = PI.pieces(10240, 13640, 12800, 160, 32, True)
    rep = PI.pieces(10240, 13640, 12800, 160, 32, False)
    assert own and rep
    assert w[PI.OWN_BASE : PI.OWN_BASE + 3 * PI.PIECES] == PI.flat(own)
    assert w[PI.REP_BASE : PI.REP_BASE + 3 * PI.PIECES] == PI.flat(rep)
    assert w[PI.PIN_AT_WORD] == 12800 and len(w) == PI.TABLE_WORDS
    assert PI.words(0, 5120, None, 160, 32) == [0] * PI.TABLE_WORDS  # (no pin: every piece rows 0, nothing moves)
    assert PI.flat([]) == [0] * (3 * PI.PIECES)


def test_pin_at_of_needs_one_position():
    def c(at, pin=True):
        return types.SimpleNamespace(pin=object() if pin else None, pin_at=at)

    assert PI.pin_at_of(types.SimpleNamespace(window={0: c(12800), 1: c(12800), 2: c(None, pin=False)})) == 12800
    assert (
        PI.pin_at_of(types.SimpleNamespace(window={0: c(12800), 1: c(1 << 19)})) is None
    )  # (disagree: direct, refused)
    assert PI.pin_at_of(types.SimpleNamespace(window={})) is None


def test_chunk_key_pin_kind(monkeypatch):
    from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PT

    ok = dict(
        acks=False,
        vis=False,
        gap_feed=False,
        keep_last_out=True,
        first_layer=0,
        host_ids=True,
        dev_ids=False,
        trace_safe=True,
        engram_ok=True,
        win_sig=((), (0,)),
    )
    monkeypatch.setenv("PONE_P_TRACE_B", "1")
    monkeypatch.delenv("PONE_P_TRACE_PIN", raising=False)
    key, why = PT.chunk_key(5120, 32, 10240, 13640, None, False, pin_write=True, **ok)
    assert key is None and why.startswith("writes the snapshot pin")
    monkeypatch.setenv("PONE_P_TRACE_PIN", "1")
    key, why = PT.chunk_key(5120, 32, 10240, 13640, None, False, pin_write=True, **ok)
    assert key is not None and key.kind == "zone_p+out+pin", (key, why)
    k2, _ = PT.chunk_key(5120, 32, 10240, 13640, None, False, pin_write=False, **ok)
    assert k2.kind == "zone_p+out" and k2 != key  # (a chunk without a pin write keeps its own trace, no extra copies)


class _Ring:
    def __init__(self):
        self.planned = {}

    def plan(self, row0, p0, n, valid, owner):
        for q in range(p0, p0 + n, 32):
            self.planned[(q // 32) % 6] = (q, min(q + 32, valid), owner)
        return []


class _PinWin:
    """a window cache stand-in with a ring and a pin, one chip (q_rows = chunk): the chunk's Python plans the ring's last 192 rows and
    the pin's [pin_at - 128, pin_at) part; book_pin_write recomputes the latter at the current pin_at"""

    CH = 5120

    def __init__(self, pin_at):
        self.ring, self.pin, self.pin_at = _Ring(), _Ring(), pin_at
        self.end = self.snap_cap = self.snap_missing = self.rtail_end = None
        self._tail_blocks = self._tail = None
        self._pin_direct = False

    def skip(self, a, b):
        pass

    def computed(self, a, b):
        self.done = (a, b)

    def _after_ring_write(self, end):
        self.end = end

    def _pin_plan(self, p0, n, valid, owner):
        a = max(p0, self.pin_at - 128, 0)
        b = min(p0 + n, self.pin_at, -(-int(valid) // 32) * 32)
        if a < b:
            self.pin.plan(a - p0, a, b - a, valid, owner)

    def book_pin_write(self, start, end):
        self._pin_plan(start, self.CH, end, 0)

    def eager(self, start, end, direct=False):
        b = -(-end // 32) * 32
        lo = max(start, b - 192)
        self.ring.plan(lo - start, lo, b - lo, end, 0)
        self._pin_plan(start, self.CH, end, 0)
        if direct:
            self._pin_direct = True
        self._after_ring_write(end)
        self.computed(start, start + self.CH)


def test_host_book_recomputes_the_pin_at_the_replay(monkeypatch):
    """a FULL chunk captured with the tip at 12800 (pin [12672, 12800)) and replayed at 30720 with the tip at 34304: the pin's bookkeeping
    is the replay's own (the capture's shifted by the start delta would say [30592, 30720)); the ring's is shifted as before
    """
    from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

    monkeypatch.setenv("PONE_P_TRACE_PIN", "1")
    w = _PinWin(12800)
    st = types.SimpleNamespace(window={0: w}, compress={})
    book = AD._HostBook(st, [0], 10240, 15360)
    w.eager(10240, 15360)
    book.stop()
    assert book.ok
    ref = _PinWin(34304)
    ref.eager(30720, 35840)
    w2 = _PinWin(34304)
    book.apply(types.SimpleNamespace(_kpf_start=1), types.SimpleNamespace(window={0: w2}, compress={}), 30720, 35840)
    assert w2.pin.planned == ref.pin.planned and w2.ring.planned == ref.ring.planned and w2.end == ref.end
    monkeypatch.delenv("PONE_P_TRACE_PIN")  # (flag off: the capture's pin calls shifted, as before)
    w3 = _PinWin(34304)
    book.apply(types.SimpleNamespace(_kpf_start=1), types.SimpleNamespace(window={0: w3}, compress={}), 30720, 35840)
    assert w3.pin.planned != ref.pin.planned


def test_host_book_refuses_a_direct_pin_copy(monkeypatch):
    from models.demos.deepseek_v41_flash_d_p.tt.runners import adapter as AD

    monkeypatch.setenv("PONE_P_TRACE_PIN", "1")
    w = _PinWin(12800)
    book = AD._HostBook(types.SimpleNamespace(window={0: w}, compress={}), [0], 10240, 15360)
    w.eager(10240, 15360, direct=True)
    book.stop()
    assert not book.ok and "direct path" in book.why


@pytest.mark.parametrize("chunk", sorted(GEOS))
def test_words_never_raise_and_fill_the_used_layout(chunk):
    """[M .46 tbr1024]: words() raised in begin_chunk at 1024 (the owned layout, which 1024 never uses, needed 4 pieces): only the layout
    the geometry writes through is filled, and a layout that does not fit stays zeros"""
    q_rows, n, owned = GEOS[chunk]
    for k in (0, 1, 2, 3):
        start = k * chunk
        for tip in range(max(128, start - 256), start + chunk + 257, 64):
            for end in (start + chunk, start + 300, start + chunk - 64):
                if not start < end <= start + chunk:
                    continue
                w = PI.words(start, end, tip, q_rows, n)  # (no raise)
                base = PI.OWN_BASE if owned else PI.REP_BASE
                other = PI.REP_BASE if owned else PI.OWN_BASE
                assert w[base : base + 3 * PI.PIECES] == PI.flat(PI.pieces(start, end, tip, q_rows, n, owned))
                if not owned:
                    assert w[other : other + 3 * PI.PIECES] == [0] * (3 * PI.PIECES)
