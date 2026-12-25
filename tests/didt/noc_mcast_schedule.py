# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The NOC integrity test's Tensix sender layouts, on the logical Tensix grid: the unicast case's senders to every
destination (from_tensix_unicast, cover_senders), and the multicast case's groups and which cores multicast together
(from_tensix_multicast). No ttnn, so the unit tests (test_noc_mcast_schedule.py) run anywhere.

Blackhole hardware bug (tt-isa-documentation BlackholeA0/NoC/MemoryMap.md, NOC_CMD_PATH_RESERVE): a multicast with
path reservation, as the dataflow API and this test send them, can lose a flit and hang the NOC when its reservation
is refused two or more hops past its sender's router, because another multicast holds the virtual channel there. So no
two multicasts of a launch pass through the same router of its NOC:
- a source never has two in flight: the kernel waits for each multicast's acks before the next one;
- the hop chains run in launches whose senders' routers are disjoint (hop_routers: a sender's own and its next
  cores'). The routers a hop passes between them, such as a harvested column, Blackhole's DRAM and ARC columns 8-9, or
  the DRAM column and the Ethernet and PCIe rows when it wraps, carry that hop only: no Tensix core sends or receives
  there, and a row (column) has one hop across each such gap;
- each corner's fan-out (the grid, its own row and column, the opposite ones) runs alone: the grid multicast crosses
  every router;
- the sweep launches (sweep_launches) have one multicast per row, per column or per two-row band, each inside its own
  rows or column: a row's multicast wraps around its row, a column's around its column, and a band's sender sits in
  the row its NOC enters the band from (NOC0 the top, NOC1 the bottom), so its route never leaves the band.
The same page: a multicast whose rectangle holds only its sender never completes with path reservation
(NOC_CMD_BRCST_SRC_INCLUDE). No group is one.
"""

from collections import namedtuple

# A kernel launch: the entries [offset, offset + size) of each sender's list, senders as logical (x, y), or None for
# every source; label names it in the log lines ("" for the unicast cases' batches)
Window = namedtuple("Window", "offset size senders label")


def cover_senders(columns, rows):
    """The logical (x, y) of the from_tensix_unicast senders that write to every destination: two in every row, on two
    diagonals (row y sends from columns y and y + shift), and at least one in every column. A request on NOC0 runs along
    its sender's row, then down the destination's column, and its response along the destination's row, then down the
    sender's column (NOC1: north first, then west). So a sender turns at every router of its row but its own, which the
    row's second sender covers, and its responses turn down its own column. 20 senders on a Blackhole Galaxy chip (13
    columns, 10 rows); with fewer rows than half the columns, each column left out gets a sender too."""
    shift = columns - rows if columns > rows else max(1, columns // 2)
    senders = {(y % columns, y) for y in range(rows)} | {((y + shift) % columns, y) for y in range(rows)}
    for x in range(columns):
        if all(sx != x for sx, _ in senders):
            senders.add((x, x % rows))
    return senders


def corners(gx, rows):
    """The corners of the gx x rows grid, row by row."""
    return sorted({(0, 0), (gx - 1, 0), (0, rows - 1), (gx - 1, rows - 1)}, key=lambda c: (c[1], c[0]))


def hop_targets(x, y, gx, rows, noc):
    """The next core in each of the NOC's directions (NOC0 east and south, NOC1 west and north), around the grid's
    edge, as (shape, core); none that is the sender itself. Every core has the same number of them."""
    step = 1 if noc == 0 else -1
    hops = (
        (("hop east", "hop west")[noc], ((x + step) % gx, y)),
        (("hop south", "hop north")[noc], (x, (y + step) % rows)),
    )
    return [(shape, c) for shape, c in hops if c != (x, y)]


def fanout_groups(x, y, gx, rows):
    """A corner's fan-out as (shape, cores, leak): the grid, its own row and column, each with the core next to it that
    must keep its poison, and the opposite row and column. [] for any other core. No group is the sender alone."""
    if (x, y) not in corners(gx, rows):
        return []
    near_y, near_x = y + 1 if y + 1 < rows else y - 1, x + 1 if x + 1 < gx else x - 1
    groups = [
        ("grid", {(i, j) for i in range(gx) for j in range(rows)}, None),
        ("row", {(i, y) for i in range(gx)}, (x, near_y) if rows > 1 else None),
        ("column", {(x, j) for j in range(rows)}, (near_x, y) if gx > 1 else None),
    ]
    if rows - 1 - y != y:
        groups.append(("opposite row", {(i, rows - 1 - y) for i in range(gx)}, None))
    if gx - 1 - x != x:
        groups.append(("opposite column", {(gx - 1 - x, j) for j in range(rows)}, None))
    return [g for g in groups if g[1] != {(x, y)}]


def hop_routers(x, y, gx, rows, noc):
    """The routers a core's hop chain multicasts start or end at: its own and its next cores'."""
    return {(x, y)} | {c for _, c in hop_targets(x, y, gx, rows, noc)}


def hop_launches(gx, rows, noc):
    """The hop chains' launches on noc: every core of the grid in exactly one, and no two cores of a launch with a
    router in common (hop_routers). The fewer launches of a greedy and a DSATUR colouring, largest launch first."""
    cores = [(x, y) for y in range(rows) for x in range(gx)]
    routers = {c: hop_routers(*c, gx, rows, noc) for c in cores}
    clash = {a: [b for b in cores if b != a and routers[a] & routers[b]] for a in cores}

    def lowest(used):
        n = 0
        while n in used:
            n += 1
        return n

    greedy = {}
    for c in cores:
        greedy[c] = lowest({greedy[o] for o in clash[c] if o in greedy})
    dsatur = {}
    while len(dsatur) < len(cores):
        c = max(
            (v for v in cores if v not in dsatur),
            key=lambda v: (len({dsatur[o] for o in clash[v] if o in dsatur}), len(clash[v]), -v[1], -v[0]),
        )
        dsatur[c] = lowest({dsatur[o] for o in clash[c] if o in dsatur})
    colour = greedy if max(greedy.values()) <= max(dsatur.values()) else dsatur
    launches = {}
    for c in cores:
        launches.setdefault(colour[c], []).append(c)
    return sorted(launches.values(), key=lambda launch: (-len(launch), launch[0][1], launch[0][0]))


def mcast_windows(gx, rows, noc, fanout_entries, max_entries):
    """The multicast case's launches on noc, in order: the hop chains' (hop_launches), the sweep launches
    (sweep_launches), then each corner alone, its fan-out's entries in batches of at most max_entries. Every source's
    entries are its hops first (as many for every core), then its one group of a sweep launch or its fan-out, so each
    launch reads the same offset of every sender's list. fanout_entries: corner -> how many entries its fan-out has."""
    hops = len(hop_targets(0, 0, gx, rows, noc))
    launches = hop_launches(gx, rows, noc) if hops else []
    windows = [
        Window(0, hops, frozenset(launch), f"hops {i + 1} of {len(launches)}") for i, launch in enumerate(launches)
    ]
    for label, groups in sweep_launches(gx, rows, noc):
        size = max(len(cores) for _, cores in groups.values())
        windows.append(Window(hops, size, frozenset(groups), label))
    for c in corners(gx, rows):
        n = fanout_entries.get(c, 0)
        batches = -(-n // max_entries)
        for b in range(batches):
            windows.append(
                Window(
                    hops + b * max_entries,
                    min(max_entries, n - b * max_entries),
                    frozenset([c]),
                    f"corner {c[0]}-{c[1]}, {b + 1} of {batches}",
                )
            )
    return windows


def sweep_launches(gx, rows, noc):
    """The sweep launches of the multicast case on noc, as (label, {sender: (shape, cores)}): one multicast along every
    row, one down every column, then two-row bands (rows 0-1, 2-3 ..., then 1-2, 3-4 ...), so that every router of the
    grid splits a multicast along its row and down its column, not only the corners' rows and columns. Each launch
    has one sender per row, column or band, whose multicast stays inside its own rows or column, so no two multicasts
    of a launch pass the same router. A band's sender is in its top row on NOC0 and its bottom row on NOC1, the row
    the NOC enters the band from. No sender is a corner or a sender of another launch, so each sender's list is its
    hops and one group."""
    used = set(corners(gx, rows))

    def pick(y, start):
        """The first core of row y from column start on, wrapping, that sends nothing else."""
        for k in range(gx):
            x = (start + k) % gx
            if (x, y) not in used:
                used.add((x, y))
                return x, y
        return None

    launches = []
    groups = {}
    for y in range(rows):
        s = pick(y, (5 * y + 2) % gx)
        if s is not None and gx > 1:
            groups[s] = ("sweep row", {(i, y) for i in range(gx)})
    launches.append(("rows", groups))
    groups = {}
    for x in range(gx):
        column = [(x, (3 * x + 1 + k) % rows) for k in range(rows)]
        sender = next((c for c in column if c not in used), None)
        if sender is not None and rows > 1:
            used.add(sender)
            groups[sender] = ("sweep column", {(x, j) for j in range(rows)})
    launches.append(("columns", groups))
    for half, first in enumerate((0, 1)):
        groups = {}
        for top in range(first, rows - 1, 2):
            s = pick(top if noc == 0 else top + 1, (4 * top + 7) % gx)
            if s is not None:
                groups[s] = ("sweep band", {(i, j) for i in range(gx) for j in (top, top + 1)})
        launches.append((f"bands {half + 1} of 2", groups))
    return [(label, groups) for label, groups in launches if groups]
