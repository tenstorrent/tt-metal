# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pone G0 (CPU, no device): a prefill piece never starts off the 512 resume grid (customer crash, 12-20).

A 362,775-token image request killed the engine: ``AssertionError: column-sharded key slab: the chunk's first entry 58653 must be a multiple of 32 x 8`` (tt/p_store.py).
vLLM rolls a piece back to the FIRST token of an image whose encoder output is not cached; that offset is arbitrary and is not "inside" the span, so the image cut left it,
P stopped there and the request's next piece started off the grid.

* a non-final piece end off the grid is cut to the grid below it (image or text), vLLM's next piece resumes at P's position (``reported``), every chunk starts on the grid;
* a piece with nothing to compute below its end is skipped (bumped), not computed;
* the customer's shape (362,775 tokens, the image at 117,306, pieces rolled back to it): every chunk of the whole prompt starts at a multiple of 512, the request finishes;
* the guard in ``PPrefill.run``: a piece that still reaches it off the grid is handed back for a restart from 0 (never an assertion in the engine loop); loud without the hook.

Run: python -m pytest --noconftest models/demos/blackhole/deepseek_v41_flash/tests/test_pone_piece_grid_cpu.py (torch + numpy, no ttnn).
"""


import pytest

from models.demos.blackhole.deepseek_v41_flash.tests.test_pone_sched_cpu import (
    FakeAdapter,
    FakeBackend,
    _call,
    _cap,
    _FakePV,
    _tok,
    _with_fake_pv,
)
from models.demos.blackhole.deepseek_v41_flash.tt import pone_driver as PD
from models.demos.blackhole.deepseek_v41_flash.tt import vllm_state as VS

GRID = 512


def _chunks(a):
    return [(c[2], c[3]) for c in a.be.calls if c[0] == "chunk"]


def test_piece_rolled_back_to_the_image_start_is_cut_to_the_grid(monkeypatch):
    monkeypatch.setenv("DSV41_PONE_IMAGES", "1")
    pv = _FakePV()  # (no cut of its own: the end 3000 is the span's first token, not inside it)
    _with_fake_pv(monkeypatch, pv)
    a = FakeAdapter()
    a.pp.chunk_vis = pv.chunk_vis
    t = _tok(9000, 6)
    span = [(3000, 600, "img-a")]
    _call(a, [(0, "I", t, 0, 3000)], mm={"pv": ["px"], "spans": [span]})
    p = a.slots.physical(0)
    life = a.pp.lc.life(p)
    assert life.pos == 2560 and a.pp.lc.reported(p) == 3000 and a.pp.stats["grid_cuts"] == 1
    assert _chunks(a) == [(0, 2560)]
    out = _call(a, [(0, "I", t, 3000, 9000)], mm={"pv": [None], "spans": [span]})
    assert out.tolist() == [100 + p] and a.pp.lc.state(p) == PD.DECODE
    assert all(lo % GRID == 0 for lo, _ in _chunks(a)) and _chunks(a)[-1][1] == 9000
    assert [len([c for c in a.be.calls if c[0] == "begin"])] == [1]  # (one life: the cut did not restart the request)


def test_text_piece_off_the_grid_is_cut_too():
    a = FakeAdapter()
    t = _tok(9000, 7)
    _call(a, [(0, "T", t, 0, 3000)])  # (a plugin without the chunk alignment: the end 3000 is off the grid)
    p = a.slots.physical(0)
    assert a.pp.lc.life(p).pos == 2560 and a.pp.lc.reported(p) == 3000
    out = _call(a, [(0, "T", t, 3000, 9000)])
    assert out.tolist() == [100 + p] and all(lo % GRID == 0 for lo, _ in _chunks(a))


def test_final_piece_and_aligned_pieces_are_untouched():
    a = FakeAdapter()
    t = _tok(7000, 8)
    _call(a, [(0, "T", t, 0, 5120)])
    out = _call(a, [(0, "T", t, 5120, 7000)])  # (the final piece ends off the grid: it is the prompt's end)
    p = a.slots.physical(0)
    assert out.tolist() == [100 + p] and a.pp.stats["grid_cuts"] == 0
    assert _chunks(a) == [(0, 5120), (5120, 7000)]


def test_piece_with_nothing_below_its_end_is_skipped_and_bumped():
    a = FakeAdapter()
    t = _tok(9000, 9)
    _call(a, [(0, "T", t, 0, 2560)])
    p = a.slots.physical(0)
    n = len(_chunks(a))
    out = _call(a, [(0, "T", t, 2560, 2900)])  # (end 2900 -> grid 2560 = its start: nothing to compute)
    assert out.tolist() == [0] and len(_chunks(a)) == n and a.pp.lc.life(p).pos == 2560
    assert a.pp.lc.reported(p) == 2900
    out = _call(a, [(0, "T", t, 2900, 9000)])  # (vLLM's next piece starts at its own 2900; P resumes at 2560)
    assert out.tolist() == [100 + p] and all(lo % GRID == 0 for lo, _ in _chunks(a))


def test_customer_shape_362775_tokens_with_the_image_at_117306(monkeypatch):
    """every chunk of the whole prompt starts on the grid, the request finishes; before the fix the chunk after the rolled-back piece started at 117306"""
    monkeypatch.setenv("DSV41_PONE_IMAGES", "1")
    pv = _FakePV()
    _with_fake_pv(monkeypatch, pv)
    a = FakeAdapter()
    a.book = VS.TokenBook(8, 400000)
    a.pp.chunk_vis = pv.chunk_vis
    total, s0, n_img = 362775, 117306, 1500
    t = _tok(total, 11)
    span = [(s0, n_img, "img-a")]
    ends = [
        40960,
        81920,
        s0,
        158720,
        199680,
        240640,
        281600,
        322560,
        total,
    ]  # (the third piece is vLLM's roll-back to the image's first token)
    st, out = 0, None
    for k, e in enumerate(ends):
        out = _call(a, [(0, "I", t, st, e)], mm={"pv": ["px" if k == 0 or k == 2 else None], "spans": [span]})
        st = e
    p = a.slots.physical(0)
    assert out.tolist() == [100 + p] and a.pp.lc.state(p) == PD.DECODE
    ch = _chunks(a)
    assert all(lo % GRID == 0 for lo, _ in ch), [c for c in ch if c[0] % GRID]
    assert ch[0][0] == 0 and ch[-1][1] == total and a.pp.stats["grid_cuts"] == 1
    assert all(ch[i][1] == ch[i + 1][0] for i in range(len(ch) - 1))  # (no gap, no overlap: P's chunks tile [0, total))
    assert int(a.book.n[p]) == total


def test_guard_hands_back_a_piece_that_starts_off_the_grid():
    be = FakeBackend()
    asked = []
    pp = PD.PPrefill(be, _cap(), restart=asked.append)
    t = _tok(9000, 12)
    out = pp.run([(0, t, 1000, 3072)], {0: 9000}, {0: False}, {0: "r"})
    assert asked == ["r"] and out == {0: (0, None)} and pp.restarted == {0}
    assert not [c for c in be.calls if c[0] == "chunk"] and pp.lc.state(0) == PD.FREE
    assert pp.stats["unaligned_starts"] == 1


def test_guard_without_a_restart_hook_is_loud_not_an_assertion_in_the_chunk():
    be = FakeBackend()
    pp = PD.PPrefill(be, _cap())
    t = _tok(9000, 13)
    with pytest.raises(ValueError, match="restart hook"):  # allow-pytest.raises: CPU test with --noconftest
        pp.run([(0, t, 1000, 3072)], {0: 9000}, {0: False}, {0: "r"})
    assert not [c for c in be.calls if c[0] == "chunk"]


def test_aligned_starts_pass_the_guard():
    be = FakeBackend()
    pp = PD.PPrefill(be, _cap(), restart=lambda rid: pytest.fail("no restart expected"))
    t = _tok(9000, 14)
    pp.run([(0, t, 0, 5120)], {0: 9000}, {0: False}, {0: "r"})
    pp.run([(0, t, 5120, 9000)], {0: 9000}, {0: True}, {0: "r"})
    assert pp.stats["unaligned_starts"] == 0
