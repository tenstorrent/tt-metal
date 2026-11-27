# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Which rows of the worker grid a DRAM bank's streaming cores are on (fused/moe/program.py place_rect). Plain
Python, no device: fused/dram/links.py evaluates the same function in its NoC link model.

A side of the chip is the worker columns from a DRAM column's first worker column to the next DRAM column. NoC 0
carries a bank's read data east along the row of the bank's endpoint, then south down the reader's column, so a core
on the endpoint's row gets its data without a turn, on EITHER side of the chip: east of the bank's own side the
stream passes the other DRAM column (or wraps round the chip's edge) and runs on along the same row.

"rect" (as it was): a bank owns two half rows of its own side: its endpoint's row and the next free row below.
"route": a bank whose endpoint row is no other bank's takes that row on BOTH sides instead (all its cores downstream
of its endpoint on its own row), unless the row is reserved on the other side; the other banks keep the rule above,
on the rows that are left. reserved: {side: rows} that stay idle (default: the rows of the first side that "rect"
leaves idle: the layer program's reduce cores live there)."""

from __future__ import annotations


def sides(anchors, grid_x):
    """[(first column, end column)] of the sides, west to east."""
    cols = sorted({a[0] for a in anchors})
    return [(x0, cols[i + 1] if i + 1 < len(cols) else grid_x) for i, x0 in enumerate(cols)]


def _below(anchors, mine, grid_y, rows_per_bank, blocked):
    """The "rect" rule for the banks ``mine`` of one side: {bank: rows}, the endpoint's row and the next rows below
    (wrapping) that are neither an endpoint row of the side nor in ``blocked``."""
    taken = {anchors[b][1] for b in mine} | set(blocked)
    rows = {b: [anchors[b][1]] for b in mine}
    for b in mine:
        y = anchors[b][1]
        for _ in range(grid_y):
            if len(rows[b]) == rows_per_bank:
                break
            y = (y + 1) % grid_y
            if y not in taken:
                taken.add(y)
                rows[b].append(y)
        assert len(rows[b]) == rows_per_bank, f"bank {b}: no free row"
    return rows


def bank_rows(anchors, grid_x, grid_y, rows_per_bank=2, route=False, reserved=None):
    """anchors: [(x, y)] the logical worker next to each bank's NoC 0 endpoint. Returns ({bank: [(side's first
    column, row)]}, {side's first column: idle rows}): a bank's half rows, nearest first."""
    anchors = [(a[0], a[1]) for a in anchors]
    sd = sides(anchors, grid_x)
    firsts = [x0 for x0, _ in sd]
    by_side = {x0: sorted((b for b in range(len(anchors)) if anchors[b][0] == x0), key=lambda b: anchors[b][1])
               for x0 in firsts}  # fmt: skip
    rect = {x0: _below(anchors, by_side[x0], grid_y, rows_per_bank, ()) for x0 in firsts}
    if not route:
        half = {b: [(x0, y) for y in rect[x0][b]] for x0 in firsts for b in by_side[x0]}
    else:
        assert rows_per_bank == 2 and len(firsts) == 2, "route: two sides, two half rows a bank"
        if reserved is None:
            used0 = {y for rows in rect[firsts[0]].values() for y in rows}
            reserved = {firsts[0]: [y for y in range(grid_y) if y not in used0]}
        reserved = {x0: set(reserved.get(x0, ())) for x0 in firsts}
        other = {firsts[0]: firsts[1], firsts[1]: firsts[0]}
        row_count = {}
        for a in anchors:
            row_count[a[1]] = row_count.get(a[1], 0) + 1
        half, claimed = {}, {x0: set() for x0 in firsts}
        for b, (x0, y) in enumerate(anchors):  # the banks that have their endpoint's row to themselves
            if row_count[y] == 1 and y not in reserved[other[x0]]:
                half[b] = [(x0, y), (other[x0], y)]
                claimed[other[x0]].add(y)
        for x0 in firsts:  # the others: the rule as it was, on the rows that are left
            rest = [b for b in by_side[x0] if b not in half]
            blocked = claimed[x0] | reserved[x0] | {anchors[b][1] for b in by_side[x0]}
            for b, rows in _below(anchors, rest, grid_y, rows_per_bank, blocked).items():
                half[b] = [(x0, y) for y in rows]
    idle = {x0: [y for y in range(grid_y) if not any((x0, y) in h for h in half.values())] for x0 in firsts}
    cells = [c for h in half.values() for c in h]
    assert len(cells) == len(set(cells)), "two banks on one half row"
    return half, idle
