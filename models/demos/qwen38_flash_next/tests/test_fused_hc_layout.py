# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The fused hyper-connection read's core layout (tt/fused/hc_read.py) on the host: the shapes it refuses, and that
every di reducer group gets workers."""

from types import SimpleNamespace

import pytest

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
