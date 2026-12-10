# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The multicast case's schedule (noc_mcast_schedule.py): no two multicasts of a launch share a router. No device:
python -m pytest -q --noconftest -p no:cacheprovider tests/didt/test_noc_mcast_schedule.py"""

import itertools

import pytest

from tests.didt.noc_mcast_schedule import corners, fanout_groups, hop_launches, hop_routers, hop_targets, mcast_windows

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
    rest = windows[len(hops) :]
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
