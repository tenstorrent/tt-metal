# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""P1D (relpf/P1D_PLAN.md test ladder L0): Plan1D routes, CPU only. Every pair on 8x4 / 4x8 / 4x4 / 2x4, ring and line,
X- and Y-first: legs on one axis each, hop counts minimal for the axis (ring: the shorter way), the turn chip on both
legs' lines, following the legs from src lands on dst; and the C++ Plan1D (ttnn.bringup.moe_block.plan_1d_table, when the
build has it) equals the Python twin, packed words included."""

import itertools

import pytest

from models.demos.deepseek_v41_flash_d_p.tt.route_1d import Route, pack, route

SHAPES = [(8, 4), (4, 8), (4, 4), (2, 4), (1, 4), (8, 1)]
CASES = [(R, C, w, xf) for (R, C) in SHAPES for w in (False, True) for xf in (True, False)]


def walk(src, legs, R, C):
    r, c = src
    for d, h in legs:
        for _ in range(h):
            if d[0] == "X":
                c = (c + (1 if d[1] == "+" else -1)) % C
            else:
                r = (r + (1 if d[1] == "+" else -1)) % R
    return r, c


def axis_min(n, a, b, wrap):
    if wrap and n > 2:
        f = (b - a) % n
        return min(f, n - f)
    return abs(b - a)


@pytest.mark.parametrize("R, C, wrap, x_first", CASES)
def test_plan_1d_python(R, C, wrap, x_first):
    for src, dst in itertools.product(itertools.product(range(R), range(C)), repeat=2):
        rt = route(src, dst, R, C, wrap, wrap, x_first)
        if src == dst:
            assert rt.n == 0 and rt.legs == ()
            continue
        same = src[0] == dst[0] or src[1] == dst[1]
        assert rt.n == (1 if same else 2), (src, dst, rt)
        assert len({d[0] for d, _ in rt.legs}) == rt.n, rt  # one leg an axis
        assert all(h >= 1 for _, h in rt.legs)
        assert walk(src, rt.legs, R, C) == dst, (src, dst, rt)
        hx = sum(h for d, h in rt.legs if d[0] == "X")
        hy = sum(h for d, h in rt.legs if d[0] == "Y")
        assert hx == axis_min(C, src[1], dst[1], wrap) and hy == axis_min(R, src[0], dst[0], wrap), (src, dst, rt)
        if rt.n == 2:
            assert walk(src, rt.legs[:1], R, C) == rt.turn
            first = rt.legs[0][0][0]
            assert first == ("X" if x_first else "Y")
        if not wrap:  # on a line the walk never leaves the mesh
            r, c = src
            for d, h in rt.legs:
                for _ in range(h):
                    if d[0] == "X":
                        c += 1 if d[1] == "+" else -1
                    else:
                        r += 1 if d[1] == "+" else -1
                    assert 0 <= r < R and 0 <= c < C, (src, dst, rt)


@pytest.mark.parametrize("R, C, wrap, x_first", CASES)
def test_plan_1d_cpp_equals_python(R, C, wrap, x_first):
    try:
        import ttnn

        tbl = ttnn.bringup.moe_block.plan_1d_table
    except (ImportError, AttributeError):
        pytest.skip("this build has no ttnn.bringup.moe_block.plan_1d_table (P1D C++ not built)")
    rows = tbl(R, C, wrap, wrap, x_first)
    assert len(rows) == (R * C) ** 2
    for s, t, n, legs, turn, packed in rows:
        py = route(tuple(s), tuple(t), R, C, wrap, wrap, x_first)
        cpp = Route(int(n), tuple((d, int(h)) for d, h in legs), tuple(turn) if n else tuple(t))
        assert (cpp.n, cpp.legs) == (py.n, py.legs), (s, t, cpp, py)
        if n == 2:
            assert cpp.turn == py.turn
        if n:
            assert int(packed) == pack(py, C), (s, t, hex(packed), hex(pack(py, C)))
