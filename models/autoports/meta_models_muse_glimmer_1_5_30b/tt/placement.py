# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Core placement of the decode program (tests/probe/stream_gap.py). Each bank's three weight streams sit in the row where
the bank's NoC0 traffic enters the grid, in the three columns after the DRAM column: no two banks share a link, and all 26
streams run at 510 GB/s per chip together (compact 2 x 7 rectangles: 467). Streams 24 / 25 read four banks each.
Activations are multicast over the two strips of 3 columns x 10 rows; the strips' other cores must keep the landing
buffers free."""

from __future__ import annotations

BANK_ROW = {0: 9, 1: 0, 2: 7, 3: 3, 4: 9, 5: 1, 6: 6, 7: 4}  # logical row where a bank's NoC0 traffic enters
STRIP_X = (0, 7)  # first column of the strips of banks 0-3 / 4-7 (chip 1's right DRAM column is one further left)
GRID = (11, 10)


def banks_of(s: int) -> list:
    """[(bank, share)] of stream s (layout.place)"""
    if s < 24:
        return [(s % 8, 1.0)]
    return [((s - 24) * 4 + i, 0.25) for i in range(4)]


def place() -> dict:
    """{"streams": {s: (x, y)}, "strips": [((x0, y0), (x1, y1))] * 2, "free": the other cores, strip cores last}"""
    at = {s: (STRIP_X[s % 8 // 4] + s // 8, BANK_ROW[s % 8]) for s in range(24)}
    at[24], at[25] = (STRIP_X[0], 5), (STRIP_X[1], 5)
    assert len(set(at.values())) == 26
    strips = [((x, 0), (x + 2, GRID[1] - 1)) for x in STRIP_X]
    inside = lambda x: any(a <= x <= a + 2 for a in STRIP_X)  # noqa: E731
    free = [(x, y) for x in range(GRID[0]) for y in range(GRID[1]) if (x, y) not in at.values()]
    return {"streams": at, "strips": strips, "free": sorted(free, key=lambda c: (inside(c[0]), c))}


if __name__ == "__main__":
    p = place()
    print(p["streams"], len(p["free"]))
