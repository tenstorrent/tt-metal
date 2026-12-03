# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 5: which NoC split pattern each regime's program gets (host only, no device)."""

import pytest
import ttnn

import ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor as pd

GRID = (11, 10)


def _plan(shape, **kw):
    kw.setdefault("output_in_l1", False)
    kw.setdefault("num_l1_banks", 1)
    kw.setdefault("out_alignment", 64)
    return pd.compute_plan(shape, GRID, **kw)


@pytest.mark.parametrize(
    "shape, kw, input_in_l1, expected",
    [
        # staged_reorder, <= 8 tiles per core: column parity.
        ((1, 128, 2560), {}, False, pd.NOC_SPLIT_COLUMNS),
        ((1, 256, 2560), {}, False, pd.NOC_SPLIT_COLUMNS),
        # staged_reorder, per-row writes, 9..511 tiles per core: the band around the middle DRAM column.
        ((1, 4096, 2560), {}, False, pd.NOC_SPLIT_BAND_STAGED),
        ((1, 128, 128, 256), {}, False, pd.NOC_SPLIT_BAND_STAGED),
        # staged_reorder, >= 512 tiles per core, or bank runs of 4 / 8 slots: no split.
        ((8, 4096, 2560), {}, False, None),
        ((1, 8192, 128), {}, False, None),
        ((1, 512, 1024, 64), {}, False, None),
        # ROW_MAJOR -> TILE from DRAM with H < 32: the write-burst band; H >= 32 / L1 sources as before.
        ((8, 1, 1536), {"to_tile": True}, False, pd.NOC_SPLIT_BAND_TILE_WRITES),
        ((1, 64, 128, 256), {"to_tile": True}, False, pd.NOC_SPLIT_CHECKERBOARD),
        ((1, 128, 256, 128), {"to_tile": True}, True, None),
        # bfloat8_b untilize: checkerboard.
        # The bfp8 and TILE -> ROW_MAJOR programs swap a band of columns (three core ranges) since the launch-cost change, not the parity.
        ((1, 32, 64, 256), {"dtype": ttnn.bfloat8_b, "in_tile_bytes": 1088}, False, pd._PARITY_TO_ROW),
        # face regime: never.
        ((1, 2048, 2048, 3), {}, False, None),
    ],
)
def test_noc_split(shape, kw, input_in_l1, expected):
    plan = _plan(shape, input_in_l1=input_in_l1, **kw)
    checkerboard = pd.to_tile_reads(plan, input_in_l1).checkerboard if plan.regime in pd._TO_TILE_REGIMES else True
    assert pd.noc_split(plan, checkerboard, input_in_l1) == expected


@pytest.mark.parametrize("pattern", [pd.NOC_SPLIT_COLUMNS, pd.NOC_SPLIT_BAND_STAGED, pd.NOC_SPLIT_BAND_TILE_WRITES])
def test_column_strips_cover_each_group_once(pattern):
    cores = [(x, y) for y in range(GRID[1]) for x in range(GRID[0])]
    for parity in (0, 1):
        group = [c for c in cores if pd._swapped_core(*c, pattern) == parity]
        ranges = pd._column_strips(group)
        assert ranges.num_cores() == len(group)
        assert all(ranges.contains(ttnn.CoreCoord(x, y)) for x, y in group)
