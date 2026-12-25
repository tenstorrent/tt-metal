# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Core placement of the decode program: the 26 weight streams in two 2 x 7 rectangles beside the two DRAM columns, one
spare core in each (the fabric hubs). Banks 0-3 answer on the left column's rows, 4-7 on the right one's."""

from __future__ import annotations

import itertools

import numpy as np
from scipy.optimize import linear_sum_assignment

BANK_ROW = {0: 9, 1: 0, 2: 7, 3: 3, 4: 9, 5: 1, 6: 6, 7: 4}  # logical row where each bank's NoC0 traffic enters


def banks_of(s: int) -> list:
    """[(bank, share)] of stream s (layout.place)"""
    if s < 24:
        return [(s % 8, 1.0)]
    return [((s - 24) * 4 + i, 0.25) for i in range(4)]


def _down(a: int, b: int) -> int:
    return (b - a) % 12 if b >= a else (b - a) + 12  # NoC0 goes down only; 12 physical rows, 10 of them workers


def side(streams: list, x0: int, y0: int, h: int = 7, w: int = 2) -> tuple:
    """({stream: core}, spare core, max column-link load in streams) for one rectangle"""
    cores = [(x0 + i, y0 + j) for i in range(w) for j in range(h)]
    cost = np.array([[sum(q * (_down(BANK_ROW[b], y) + 0.5 * (x - x0)) for b, q in banks_of(s)) for x, y in cores]
                     for s in streams])  # fmt: skip
    r, c = linear_sum_assignment(cost)
    at = {streams[i]: cores[j] for i, j in zip(r, c)}
    spare = [k for k in cores if k not in at.values()]
    load = {}
    for s, (x, y) in at.items():
        for b, q in banks_of(s):
            for d in range(_down(BANK_ROW[b], y)):
                load[(x, (BANK_ROW[b] + d) % 12)] = load.get((x, (BANK_ROW[b] + d) % 12), 0) + q
    return at, spare, max(load.values()), float(cost[r, c].sum())


def place(xl: int = 0, xr: int = 7) -> dict:
    """{"streams": {s: (x, y)}, "hubs": [(x, y), (x, y)], "rects": [((x0, y0), (x1, y1))] * 2}"""
    left = [s for s in range(26) if banks_of(s)[0][0] < 4]
    right = [s for s in range(26) if s not in left]
    out, hubs, rects = {}, [], []
    for st, x0 in ((left, xl), (right, xr)):
        best = min((side(st, x0, y0) + (y0,) for y0 in range(4)), key=lambda t: (t[2], t[3]))
        out.update(best[0])
        hubs += best[1]
        rects.append(((x0, best[4]), (x0 + 1, best[4] + 6)))
    return {"streams": out, "hubs": hubs, "rects": rects}


if __name__ == "__main__":
    p = place()
    print(p)
    assert len(set(p["streams"].values()) | set(p["hubs"])) == 28
