# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""halfprog's strip search without a device: a strip starts at its bank's nearest worker when that fits, else takes the
nearest row and start that fit (p300c's grid), and strips stay inside the grid, row-contiguous and disjoint."""

import itertools

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn.fused.halfprog import strip_cells


def test_fitting_origin_keeps_the_original_strip():
    assert strip_cells((2, 0), 5, 11, 10, set()) == [(2, 0), (3, 0), (4, 0), (5, 0), (6, 0)]


def test_right_edge_origin_shifts_left_on_its_row():
    # p300c (qb2): bank 4's nearest worker (7, 9) with a 5-wide strip in an 11-wide grid
    assert strip_cells((7, 9), 5, 11, 10, set()) == [(6, 9), (7, 9), (8, 9), (9, 9), (10, 9)]


def test_taken_row_moves_to_the_nearest_row():
    used = {(x, 9) for x in range(11)}
    assert strip_cells((7, 9), 5, 11, 10, used) == [(6, 8), (7, 8), (8, 8), (9, 8), (10, 8)]


def test_no_room_returns_none():
    assert strip_cells((0, 0), 5, 4, 2, set()) is None


@pytest.mark.parametrize("gx, gy", [(11, 10), (12, 10), (10, 10)])
def test_eight_strips_anywhere_stay_disjoint_and_inside(gx, gy):
    for origins in itertools.islice(itertools.product(range(gx), range(gy)), 0, gx * gy, 7):
        used: set = set()
        for bank in range(8):
            x0, y0 = (origins[0] + 3 * bank) % gx, (origins[1] + bank) % gy
            cells = strip_cells((x0, y0), 5, gx, gy, used)
            assert cells is not None
            assert all(0 <= x < gx and 0 <= y < gy for x, y in cells)
            assert len({y for _, y in cells}) == 1 and [x for x, _ in cells] == list(
                range(cells[0][0], cells[0][0] + 5)
            )
            assert not used & set(cells)
            used |= set(cells)
