# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The fused hyper-connection read's core layout (tt/fused/hc_read.py) on the host: the shapes it refuses, and that
every di reducer group gets workers, and that its programs' core sets are a few rectangles (merged_core_ranges)."""

from types import SimpleNamespace

import pytest

import ttnn
from models.demos.qwen38_flash_next.tt.fused import program as fp
from models.demos.qwen38_flash_next.tt.fused.hc_read import _group_bounds, layout

GRID = SimpleNamespace(x=12, y=10)  # the Galaxy chips' compute grid


def _nonempty(workers, reducers):
    bounds = _group_bounds(len(workers), len(reducers))
    return all(lo < hi for lo, hi in zip(bounds, bounds[1:]))


def test_flash_next_layout():
    """4 streams of 80 tiles, 11 di tiles: 80 workers and 3 groups of 11 reducers."""
    workers, reducers, cps = layout(4, 80, 11, GRID)
    assert (len(workers), len(reducers), cps) == (80, 3, 20)
    assert all(len(group) == 11 for group in reducers)
    assert _nonempty(workers, reducers)


@pytest.mark.parametrize("streams", [1, 2, 3])
def test_every_reducer_group_has_workers(streams):
    """Fewer workers than the grid has room for groups: the groups never outnumber the workers."""
    workers, reducers, _ = layout(streams, 4, 2, GRID)
    assert 1 <= len(reducers) <= len(workers)
    assert _nonempty(workers, reducers)


def test_program_b_has_no_reducers():
    assert layout(4, 80, 0, GRID)[1] == []


@pytest.mark.parametrize(
    "streams, hidden_tiles, ndi, message",
    [
        (0, 80, 11, "0 streams"),
        (4, 80, -1, "-1 di tiles"),
        (4, 0, 11, "do not split"),
        (4, 6, 11, "do not split"),
    ],
    ids=["no-streams", "negative-ndi", "empty-stream", "partial-worker"],
)
def test_unsupported_shapes_are_refused(streams, hidden_tiles, ndi, message, expect_error):
    with expect_error(ValueError, message):
        layout(streams, hidden_tiles, ndi, GRID)


def test_a_grid_without_room_for_the_reducers_is_refused(expect_error):
    with expect_error(ValueError, "do not fit"):
        layout(4, 80, 11, SimpleNamespace(x=8, y=10))


# ================================================================================================ merged core ranges


def _cores(ranges):
    return {
        (x, y) for r in ranges.ranges() for x in range(r.start.x, r.end.x + 1) for y in range(r.start.y, r.end.y + 1)
    }


def _coords(cores):
    return {(c.x, c.y) for c in cores}


def test_the_flash_next_read_is_a_few_rectangles_of_exactly_its_cores():
    """80 workers, 33 reducers (column-major from (0, 0), workers first): the workers are 8 full columns, the reducers
    and the union a partial column plus full columns each, instead of one range per core (113 for program A)."""
    workers, reducers, _ = layout(4, 80, 11, GRID)
    flat = [c for group in reducers for c in group]
    for cores, most in ((workers, 1), (flat, 2), (workers + flat, 2)):
        ranges = fp.merged_core_ranges(cores)
        assert len(ranges.ranges()) <= most
        assert _cores(ranges) == _coords(cores) and ranges.num_cores() == len(cores)


@pytest.mark.parametrize("start, count", [(0, 1), (3, 4), (7, 25), (95, 25), (0, 120)])
def test_a_column_major_block_from_any_core_is_at_most_three_rectangles(start, count):
    cores = [ttnn.CoreCoord(k // GRID.y, k % GRID.y) for k in range(start, start + count)]
    ranges = fp.merged_core_ranges(cores)
    assert len(ranges.ranges()) <= 3
    assert _cores(ranges) == _coords(cores)


def test_scattered_cores_keep_exactly_their_cores():
    coords = [(0, 0), (0, 2), (1, 0), (1, 2), (3, 5), (3, 6), (4, 6)]
    cores = [ttnn.CoreCoord(x, y) for x, y in coords]
    ranges = fp.merged_core_ranges(cores)
    assert _cores(ranges) == set(coords) and ranges.num_cores() == len(coords)
    assert len(ranges.ranges()) == 4  # (0..1, 0), (0..1, 2), (3, 5..6), (4, 6)


def test_repeated_cores_are_refused(expect_error):
    with expect_error(ValueError, "1 repeated"):
        fp.merged_core_ranges([ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0)])
