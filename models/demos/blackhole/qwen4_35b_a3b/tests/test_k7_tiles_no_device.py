# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-V (D-796), CPU only: the per-tile loops of the one-tile row ops (HC read / write, greedy tail).  ``QWEN4_K7_ROWS`` default OFF."""

from types import SimpleNamespace

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import tile_loop as TL


# ---------------------------------------------------------------- tile arithmetic
def test_tile_arithmetic(expect_error):
    assert [TL.tile_count(r) for r in (1, 32, 33, 64, 128)] == [1, 1, 2, 2, 4]
    assert [TL.tile_live(48, t) for t in range(2)] == [32, 16]
    with expect_error(ValueError, "outside the 2 tiles"):
        TL.tile_live(64, 2)
    # gate_rows (live rows of the whole round) per tile: full tile -> None (whole-tile gate), partial -> its prefix
    assert [TL.tile_gate_rows(None, 64, t) for t in range(2)] == [None, None]
    assert [TL.tile_gate_rows(64, 64, t) for t in range(2)] == [None, None]
    assert [TL.tile_gate_rows(48, 64, t) for t in range(2)] == [None, 16]
    assert [TL.tile_gate_rows(20, 64, t) for t in range(2)] == [
        20,
        1,
    ]  # a tile with no live gate row still runs: 1 row, finite junk, never read
    assert TL.tile_gate_rows(10, 10, 0) == 10


# ---------------------------------------------------------------- HC read / write: right tile to the right call
class _Dev:
    def device(self):
        return "mesh"


class _T(_Dev):
    def __init__(self, name):
        self.name = name


def test_gr_read_tiles_calls_the_op_per_tile_with_one_layout(monkeypatch):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gr_read as grr

    made, calls = [], []
    monkeypatch.setattr(grr, "Layout", lambda mesh: made.append(mesh) or SimpleNamespace(id=len(made)))
    monkeypatch.setattr(
        grr, "gr_read", lambda r, st, **kw: calls.append((r, st, kw)) or (("block", r.name), ("coef", r.name))
    )
    st = {"w": 1}
    rs = [_T("t0"), _T("t1")]
    out = TL.gr_read_tiles(rs, st, 48, gate_rows=48, sigmoid_mode=2)
    assert out == [(("block", "t0"), ("coef", "t0")), (("block", "t1"), ("coef", "t1"))]
    assert len(made) == 1 and calls[0][2]["layout"] is calls[1][2]["layout"]  # ONE layout for every tile
    assert calls[0][1] is calls[1][1] is st  # one weight state
    assert [c[2]["gate_rows"] for c in calls] == [None, 16] and all(
        c[2]["sigmoid_mode"] == 2 and c[2]["absorb"] is None for c in calls
    )
    calls.clear()
    TL.gr_read_tiles(rs, st, 64, absorbs=[("red0", "cp0"), ("red1", "cp1")], layout="L")
    assert [c[2]["absorb"] for c in calls] == [("red0", "cp0"), ("red1", "cp1")] and all(
        c[2]["layout"] == "L" for c in calls
    )


def test_gr_write_tiles(monkeypatch, expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gr_write as grw

    calls = []
    monkeypatch.setattr(grw, "gr_write", lambda b, r, i, **kw: calls.append((b, r, i, kw)) or ("new", r))
    out = TL.gr_write_tiles(["b0", "b1"], ["r0", "r1"], ["i0", "i1"], 64, variant="bc")
    assert out == [("new", "r0"), ("new", "r1")] and [c[:3] for c in calls] == [("b0", "r0", "i0"), ("b1", "r1", "i1")]
    assert all(c[3] == {"variant": "bc"} for c in calls)
    with expect_error(ValueError, "1 tiles for 64 rows"):
        TL.gr_write_tiles(["b0"], ["r0", "r1"], ["i0", "i1"], 64)


# ---------------------------------------------------------------- greedy tail: one token row per tile
def test_greedy_tiles(monkeypatch, expect_error):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import greedy_tail as gt

    monkeypatch.setattr(gt, "greedy_candidates", lambda lg, **kw: ("cand", lg.tag, kw))
    seen = []
    monkeypatch.setattr(gt, "resolve", lambda g, tb, vs, into=None, **kw: seen.append((g, tb, vs, into)) or ("tok", g))
    lg = lambda n, tag: SimpleNamespace(shape=(1, 1, n, 64), tag=tag)  # noqa: E731
    assert TL.greedy_candidates_tiles([lg(32, "a"), lg(16, "b")], 48, packed_lanes=16) == [
        ("cand", "a", {"packed_lanes": 16}),
        ("cand", "b", {"packed_lanes": 16}),
    ]
    with expect_error(ValueError, "expected 16"):
        TL.greedy_candidates_tiles([lg(32, "a"), lg(32, "b")], 48)
    assert TL.resolve_tiles(["g0", "g1"], "tb", "vs", 64, intos=["i0", "i1"]) == [("tok", "g0"), ("tok", "g1")]
    assert seen == [("g0", "tb", "vs", "i0"), ("g1", "tb", "vs", "i1")]
    # token rows -> compact ids: lane r of tile t = compact row 32 t + r
    rows = [
        np.arange(32, dtype=np.float32).reshape(1, 1, 1, 32),
        100 + np.arange(32, dtype=np.float32).reshape(1, 1, 1, 32),
    ]
    assert (TL.token_ids(rows, 64) == np.concatenate([np.arange(32), 100 + np.arange(32)])).all()
    assert TL.token_ids(rows, 48).shape == (48,)
