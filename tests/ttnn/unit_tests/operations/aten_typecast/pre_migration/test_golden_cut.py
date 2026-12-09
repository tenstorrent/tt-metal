# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut for aten_typecast, through the acceptance suite's route selection (``aten_typecast_op``).

The golden suite (eval/golden_tests/aten_typecast) has no INPUTS grid: all its 25 cells are hand-pinned LOOSE_CASES.
This cut takes 17 of them, chosen so that every value of every axis the op's SUPPORTED lists appears at least once
(src: all nine, dst: all nine, layout: TILE, alignment: tile_aligned and non_aligned; values combined freely, never
their product), plus the golden suite's smallest input, (1,) int64 -> float32, its largest, (1, 128, 3072)
bfloat16 -> float32 (384 tiles), and the other shapes that do the most work per call: (64, 4096) (256 tiles) and the
(2, 3, 64, 512) pair grid (192 tiles, uneven over the cores). Every case runs the golden suite's own input
(helpers.make_input, seed 0), reference (helpers.pytorch_aten_typecast) and check (helpers.check_exact: exact values).
EXCLUSIONS and INVALID are empty, so no cell of the cut is excluded.
"""

from __future__ import annotations

import pytest
import ttnn

from eval.golden_tests.aten_typecast.feature_spec import INVALID, LOOSE_CASES
from tests.ttnn.unit_tests.operations.aten_typecast.pre_migration.aten_typecast_cases import (
    assert_converted,
    golden_make_input,
    to_device,
)
from tests.ttnn.unit_tests.operations.aten_typecast.pre_migration.test_acceptance import (  # noqa: F401  (fixture)
    _dispatched_once,
    aten_typecast_op,
)
from ttnn.operations.aten_typecast import EXCLUSIONS, INPUT_TAGGERS, SUPPORTED

F8 = "float8_e4m3fn"
GRID = (2, 3, 64, 512)

CUT = [
    pytest.param((1,), "int64", "float32", id="smallest-1-int64-f32"),
    pytest.param((1, 128, 3072), "bfloat16", "float32", id="largest-1x128x3072-bf16-f32"),
    pytest.param((64, 4096), "float32", "float32", id="64x4096-f32-f32"),
    pytest.param(GRID, "float32", "bfloat16", id="grid-f32-bf16"),
    pytest.param(GRID, "float32", "int32", id="grid-f32-int32"),
    pytest.param(GRID, "int32", "int16", id="grid-int32-int16"),
    pytest.param(GRID, "int16", "int8", id="grid-int16-int8"),
    pytest.param(GRID, "int8", "uint8", id="grid-int8-uint8"),
    pytest.param(GRID, "uint8", "int8", id="grid-uint8-int8"),
    pytest.param(GRID, "int64", "bool", id="grid-int64-bool"),
    pytest.param(GRID, "bool", "float32", id="grid-bool-f32"),
    pytest.param(GRID, "bfloat16", "int64", id="grid-bf16-int64"),
    pytest.param(GRID, "int32", F8, id="grid-int32-f8"),
    pytest.param(GRID, F8, "float32", id="grid-f8-f32"),
    pytest.param((3, 50, 200), "int32", "bfloat16", id="3x50x200-int32-bf16"),
    pytest.param((1, 1, 16, 128), "bfloat16", "float32", id="1x1x16x128-bf16-f32"),
    pytest.param((1, 1, 1024), "float32", "bfloat16", id="1x1x1024-f32-bf16"),
]


@pytest.mark.parametrize("shape,src,dst", CUT)
def test_golden_cut(aten_typecast_op, device, shape, src, dst):
    x = golden_make_input(shape, src, dst, seed=0)  # the golden suite's own input (run_aten_typecast's seed)
    out = aten_typecast_op(to_device(x, src, device), src=src, dst=dst)
    _dispatched_once(aten_typecast_op)
    assert_converted(out, x, dst)


def _axes(shape, src, dst):
    pinned = {"src": src, "dst": dst, "layout": ttnn.TILE_LAYOUT}
    return {**pinned, **{name: tag((list(shape),), pinned) for name, tag in INPUT_TAGGERS.items()}}


def test_the_cut_covers_supported():
    """Host-only bookkeeping: every cut case is a golden LOOSE_CASES cell (same shape, src and dst), none is INVALID or
    excluded, and together they reach every value of every SUPPORTED axis."""
    golden = {(tuple(c["inputs"][0]), c["src"], c["dst"]) for c in LOOSE_CASES}
    cells = [_axes(*p.values) for p in CUT]
    for p in CUT:
        assert tuple(p.values) in golden, f"{p.id} is not a golden LOOSE_CASES cell"
    assert not INVALID and not EXCLUSIONS, "the cut assumes no INVALID / EXCLUSIONS cells; re-check it"
    for axis, allowed in SUPPORTED.items():
        seen = {cell[axis] for cell in cells}
        assert set(allowed) <= seen, f"SUPPORTED[{axis!r}] values {set(allowed) - seen} are not in the cut"
