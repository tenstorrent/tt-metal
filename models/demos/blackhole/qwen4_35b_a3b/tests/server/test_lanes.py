# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the plugin slot -> physical lane table (pure Python)."""

import random

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.lanes import LaneTable


def test_identity_and_none_remap():
    t = LaneTable(4)
    t.remap(None)
    assert t.lane == [0, 1, 2, 3]


def test_remap_is_absolute_and_composes():
    t = LaneTable(4)
    t.remap([2, 0, 1, 3])  # slot i now reads old slot remap[i]: slot 0 -> the lane that held slot 2
    assert t.lane == [2, 0, 1, 3]
    t.remap([1, 0, 3, 2])
    assert t.lane == [0, 2, 3, 1]


@pytest.mark.parametrize("bad", [[0, 0, 1, 2], [0, 1, 2], [0, 1, 2, 4], [0, 1, 2, 3, 3]])
def test_remap_must_be_a_permutation(bad, expect_error):
    t = LaneTable(4)
    with expect_error(ValueError, "permutation"):
        t.remap(bad)
    assert t.lane == [0, 1, 2, 3]  # a refused remap changes nothing


def test_random_remaps_stay_a_permutation_and_state_follows_the_slot():
    rng = random.Random(7)
    n = 8
    t = LaneTable(n)
    owner = {s: f"req{s}" for s in range(n)}  # request living in slot s, state in lane lane[s]
    lane_state = {s: f"req{s}" for s in range(n)}  # lane -> who wrote its state
    for _ in range(50):
        r = list(range(n))
        rng.shuffle(r)
        t.remap(r)
        owner = {i: owner[r[i]] for i in range(n)}  # the plugin's view: slot i now holds old slot r[i]'s request
        assert sorted(t.lane) == list(range(n))
        assert all(
            lane_state[t.lane[s]] == owner[s] for s in range(n)
        )  # the lane under slot s still holds that request's state


def test_row_lane_roundtrip():
    t = LaneTable(4)
    t.remap([3, 1, 0, 2])
    rows = np.array([10, 11, 12, 13])
    lanes = t.to_lanes(rows)
    assert [lanes[t.lane[i]] for i in range(4)] == [10, 11, 12, 13]
    assert (t.to_rows(lanes) == rows).all()
