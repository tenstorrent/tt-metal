# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The Tensix sender layouts (noc_mcast_schedule.py): the unicast case's senders cover every router path every Tensix
core would, and no two multicasts of a launch share a router. No device:
python -m pytest -q --noconftest -p no:cacheprovider tests/didt/test_noc_mcast_schedule.py"""

import itertools

import pytest

from tests.didt.noc_mcast_schedule import (
    corners,
    cover_senders,
    fanout_groups,
    hop_launches,
    hop_routers,
    hop_targets,
    mcast_windows,
    sweep_launches,
)

GRIDS = [(13, 10), (14, 10), (12, 10), (13, 5), (7, 10), (13, 2), (13, 1), (1, 10), (2, 2)]
# Blackhole: Tensix in NOC0 columns 1-7 and 10-16 and rows 2-11 of a 17 x 12 torus; DRAM in columns 0 and 9, ARC and
# the router column 8, Ethernet in row 1, PCIe and ARC in row 0. A Galaxy chip has one harvested column, a P150 two.
TENSIX_COLUMNS = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16]
NOC_COLUMNS, NOC_ROWS = 17, 12


@pytest.mark.parametrize("noc", [0, 1])
@pytest.mark.parametrize("gx,rows", GRIDS)
def test_every_core_runs_its_hops_once_and_no_launch_shares_a_router(gx, rows, noc):
    launches = hop_launches(gx, rows, noc)
    cores = [c for launch in launches for c in launch]
    assert sorted(cores) == sorted((x, y) for x in range(gx) for y in range(rows))
    for launch in launches:
        for a, b in itertools.combinations(launch, 2):
            assert not hop_routers(*a, gx, rows, noc) & hop_routers(*b, gx, rows, noc), (a, b)


@pytest.mark.parametrize("noc", [0, 1])
def test_launch_counts(noc):
    assert [len(launch) for launch in hop_launches(13, 10, noc)] == [36, 36, 36, 14, 8]  # a Galaxy chip
    assert len(hop_launches(14, 10, noc)) == 4
    assert len(hop_launches(12, 10, noc)) == 4  # a P150 (QuietBox)


def physical_route(a, b, noc, columns):
    """The NOC routers a one-receiver multicast from logical core a to its neighbour b passes, on Blackhole's torus:
    along the row (NOC0 east, NOC1 west) or the column (NOC0 south, NOC1 north), ends included."""
    (ax, ay), (bx, by) = (columns[a[0]], a[1] + 2), (columns[b[0]], b[1] + 2)
    step = 1 if noc == 0 else -1
    route = [(ax, ay)]
    while route[-1] != (bx, by):
        x, y = route[-1]
        route.append(((x + step) % NOC_COLUMNS, y) if ay == by else (x, (y + step) % NOC_ROWS))
    return set(route)


@pytest.mark.parametrize("noc", [0, 1])
@pytest.mark.parametrize(
    "harvested", [(c,) for c in TENSIX_COLUMNS] + [(4, 13), (7, 10), (12, 13), (1, 2), (15, 16), (1, 16)]
)
def test_routes_between_neighbours_share_no_router_in_a_launch(harvested, noc):
    """Disjoint ends are enough: the routers between neighbours (harvested columns, columns 8-9, the wrap through the
    DRAM column and the Ethernet and PCIe rows) carry one hop each."""
    columns = [c for c in TENSIX_COLUMNS if c not in harvested]
    gx, rows = len(columns), 10
    for launch in hop_launches(gx, rows, noc):
        used = {}
        for core in launch:
            for _, target in hop_targets(*core, gx, rows, noc):
                for router in physical_route(core, target, noc, columns):
                    assert used.setdefault(router, core) == core, f"{core} and {used[router]} both pass {router}"


@pytest.mark.parametrize("noc", [0, 1])
def test_each_corner_fans_out_alone_after_the_hops(noc):
    fanout = {
        c: sum(len(cores) + (leak is not None) for _, cores, leak in fanout_groups(*c, 13, 10)) for c in corners(13, 10)
    }
    assert set(fanout.values()) == {178}  # grid 130, row 13 + leak, column 10 + leak, opposite row 13, column 10
    windows = mcast_windows(13, 10, noc, fanout, 64)
    hops = [w for w in windows if w.label.startswith("hops")]
    assert [(w.offset, w.size) for w in hops] == [(0, 2)] * 5
    assert sorted(c for w in hops for c in w.senders) == sorted((x, y) for x in range(13) for y in range(10))
    sweeps = windows[len(hops) : len(hops) + 4]
    assert [(w.label, w.offset, w.size, len(w.senders)) for w in sweeps] == [
        ("rows", 2, 13, 10),
        ("columns", 2, 10, 13),
        ("bands 1 of 2", 2, 26, 5),
        ("bands 2 of 2", 2, 26, 4),
    ]
    rest = windows[len(hops) + len(sweeps) :]
    for corner, batches in zip(corners(13, 10), (rest[i : i + 3] for i in range(0, len(rest), 3))):
        assert [(w.offset, w.size, w.senders) for w in batches] == [
            (o, s, {corner}) for o, s in ((2, 64), (66, 64), (130, 50))
        ]
        assert batches[0].label == f"corner {corner[0]}-{corner[1]}, 1 of 3"
    assert len(rest) == 12


@pytest.mark.parametrize("gx,rows", [(13, 10), (13, 1), (1, 10), (2, 1), (1, 1)])
def test_no_multicast_is_to_its_sender_alone(gx, rows):
    """NOC_CMD_BRCST_SRC_INCLUDE: such a multicast never completes with path reservation."""
    for x, y in itertools.product(range(gx), range(rows)):
        assert all(c != (x, y) for _, c in hop_targets(x, y, gx, rows, 0) + hop_targets(x, y, gx, rows, 1))
        assert all(cores != {(x, y)} for _, cores, _ in fanout_groups(x, y, gx, rows))
    assert [shape for shape, _, _ in fanout_groups(0, 0, 13, 1)] == ["grid", "row", "opposite column"]
    assert fanout_groups(0, 0, 1, 1) == []


def test_hops_wrap_around_the_grid():
    assert hop_targets(12, 9, 13, 10, 0) == [("hop east", (0, 9)), ("hop south", (12, 0))]
    assert hop_targets(0, 0, 13, 10, 1) == [("hop west", (12, 0)), ("hop north", (0, 9))]
    assert fanout_groups(5, 5, 13, 10) == []  # not a corner


@pytest.mark.parametrize("gx,rows", GRIDS)
def test_cover_senders_are_two_in_every_row_and_one_in_every_column(gx, rows):
    senders = cover_senders(gx, rows)
    assert all(0 <= x < gx and 0 <= y < rows for x, y in senders)
    assert {x for x, _ in senders} == set(range(gx))
    assert all(sum(1 for _, y in senders if y == r) >= min(2, gx) for r in range(rows))


def test_cover_senders_of_a_galaxy_chip_are_two_diagonals():
    assert cover_senders(13, 10) == {(y, y) for y in range(10)} | {(y + 3, y) for y in range(10)}


# The unicast case's other Blackhole endpoints: Ethernet in row 1 above the Tensix columns, each GDDR channel's endpoint
# per NOC from the bank table (blackhole_140_arch.yaml dram_views, worker_endpoint), and PCIe (a Galaxy chip's), ARC
# and the four X280 tiles
ETHERNET = [(x, 1) for x in TENSIX_COLUMNS]
GDDR = {
    0: [(0, 11), (0, 2), (0, 9), (0, 5), (9, 11), (9, 3), (9, 8), (9, 6)],
    1: [(0, 1), (0, 10), (0, 4), (0, 7), (9, 1), (9, 10), (9, 4), (9, 7)],
}
OTHER_ENDPOINTS = [(11, 0), (8, 0), (8, 3), (8, 5), (8, 7), (8, 9)]


def unicast_route(noc, src, dst):
    """(router, in, out) for every router a unicast packet passes on Blackhole's torus, "L" for the tile's own port:
    NOC0 east along the source's row, then south; NOC1 north along the source's column, then west."""
    (x, y), came, hops = src, "L", []
    legs = [(0, 1, "E", "W"), (1, 1, "S", "N")] if noc == 0 else [(1, -1, "N", "S"), (0, -1, "W", "E")]
    for axis, step, leave, arrive in legs:
        while (x, y)[axis] != dst[axis]:
            hops.append(((x, y), came, leave))
            x, y = ((x + step) % NOC_COLUMNS, y) if axis == 0 else (x, (y + step) % NOC_ROWS)
            came = arrive
    return hops + [((x, y), came, "L")]


def router_paths(pairs):
    """What (sender, destinations per NOC) pairs exercise: every router's input-to-output path per NOC, for the
    requests (sender to destination: the writes and read requests) and for the responses (the acks and read data)."""
    return {
        (noc, *hop, kind)
        for src, dests in pairs
        for noc in (0, 1)
        for dst in dests(noc)
        for kind, a, b in (("request", src, dst), ("response", dst, src))
        for hop in unicast_route(noc, a, b)
    }


@pytest.mark.parametrize("harvested", [(), (4,), (7, 10)])
def test_the_unicast_senders_cover_every_path_every_tensix_core_would(harvested):
    """cover_senders to every endpoint, every other Tensix core to every Ethernet core and the next core in its row,
    and the Ethernet step (every Ethernet core to every endpoint) exercise every router path, and every way in and out
    of a core, that every Tensix core writing to every endpoint would."""
    columns = [c for c in TENSIX_COLUMNS if c not in harvested]
    tensix = [(x, y + 2) for y in range(10) for x in columns]
    full = {(columns[x], y + 2) for x, y in cover_senders(len(columns), 10)}

    def everything(src):
        return lambda noc: [t for t in tensix + ETHERNET if t != src] + GDDR[noc] + OTHER_ENDPOINTS

    def ethernet_and_next(src):
        return lambda noc: ETHERNET + [(columns[(columns.index(src[0]) + 1) % len(columns)], src[1])]

    wanted = router_paths([(t, everything(t)) for t in tensix])
    layout = [(t, everything(t) if t in full else ethernet_and_next(t)) for t in tensix]
    got = router_paths(layout + [(e, everything(e)) for e in ETHERNET])
    assert len(full) == 20 and not wanted - got, sorted(wanted - got)[:8]


@pytest.mark.parametrize("noc", [0, 1])
@pytest.mark.parametrize("gx,rows", GRIDS)
def test_sweep_senders_are_no_corners_and_send_in_one_launch(gx, rows, noc):
    """Each sender's list is its hops and one group, so the launch windows line up."""
    senders = [s for _, groups in sweep_launches(gx, rows, noc) for s in groups]
    assert len(senders) == len(set(senders)) and not set(senders) & set(corners(gx, rows))
    for _, groups in sweep_launches(gx, rows, noc):
        for (x, y), (_, cores) in groups.items():
            assert (x, y) in cores and all(0 <= cx < gx and 0 <= cy < rows for cx, cy in cores)


@pytest.mark.parametrize("noc", [0, 1])
def test_every_row_and_column_has_a_sweep_and_every_row_a_band(noc):
    launches = dict(sweep_launches(13, 10, noc))
    assert sorted(y for _, y in launches["rows"]) == list(range(10))
    assert sorted(x for x, _ in launches["columns"]) == list(range(13))
    band_rows = [
        min(y for _, y in cores) for half in ("bands 1 of 2", "bands 2 of 2") for _, cores in launches[half].values()
    ]
    assert sorted(band_rows) == list(range(9))  # a band starting at every row but the last


def mcast_routers(sender, cores, noc, columns):
    """The routers a multicast from logical core sender to the rectangle of cores passes, on Blackhole's torus: the
    route to the corner its NOC enters by (NOC0 the top-left, routed east then south; NOC1 the bottom-right, north
    then west), then every router of the rectangle, the non-worker columns between its cores included."""
    phys = lambda c: (columns[c[0]], c[1] + 2)
    xs, ys = [phys(c)[0] for c in cores], [phys(c)[1] for c in cores]
    entry = (min(xs), min(ys)) if noc == 0 else (max(xs), max(ys))
    (x, y), step = phys(sender), 1 if noc == 0 else -1
    routers = {(x, y)}
    for axis in (0, 1) if noc == 0 else (1, 0):
        while (x, y)[axis] != entry[axis]:
            x, y = ((x + step) % NOC_COLUMNS, y) if axis == 0 else (x, (y + step) % NOC_ROWS)
            routers.add((x, y))
    return routers | {(i, j) for i in range(min(xs), max(xs) + 1) for j in range(min(ys), max(ys) + 1)}


@pytest.mark.parametrize("noc", [0, 1])
@pytest.mark.parametrize("harvested", [(), (4,), (13,), (1,), (16,), (7, 10)])
def test_sweep_multicasts_share_no_router_in_a_launch(harvested, noc):
    """The Blackhole path-reservation rule for the sweep launches: every multicast stays inside its own rows or
    column, its route to the rectangle included."""
    columns = [c for c in TENSIX_COLUMNS if c not in harvested]
    for label, groups in sweep_launches(len(columns), 10, noc):
        used = {}
        for sender, (_, cores) in groups.items():
            for router in mcast_routers(sender, cores, noc, columns):
                assert used.setdefault(router, sender) == sender, f"{label}: {sender} and {used[router]} pass {router}"


def test_a_band_sent_from_the_wrong_row_would_cross_the_others():
    """The check above can fail: on NOC1 a band's sender in its top row reaches the band round the whole column."""
    columns = TENSIX_COLUMNS[:7] + TENSIX_COLUMNS[8:]
    band = {(i, j) for i in range(13) for j in (2, 3)}
    outside = (columns[0], 6)  # NOC row 6: logical row 4, two rows below the band's rows 2-3 (NOC rows 4-5)
    assert outside in mcast_routers((0, 2), band, 1, columns)
    assert outside not in mcast_routers((0, 3), band, 1, columns)
