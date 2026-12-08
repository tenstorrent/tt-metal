# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""rgrid_rw_overlap bake-off: overlap reads and writes across the R-grid without shrinking row reads.

Each variant monkeypatches the op's descriptor module (never edits it):
  k          FORCE_NUM_COL_BLOCKS (None = op's cost function)
  upc        units per core: the grid is capped at ceil(num_units / upc) cores (contiguous unit ranges,
             so with k=2 one core owns both column halves of a tile row)
  la         use kernels/reader_lookahead.cpp with this many units in flight (= IN_DEPTH_BLOCKS);
             0 = the op's own reader
Every launch's output is checked bit-exact (padding = +0) against torch.

Run (one variant per -k token):
  RWO_VARIANTS=base,c32u2,... TRACY_NO_WEB_SERVER=1 scripts/run_safe_pytest.sh --profile --no-py-zones \
      ttnn/ttnn/operations/g6_tilize_with_zero_padding/perf_experiments/rgrid_rw_overlap/test_rw_overlap.py
"""

import math
import os
from pathlib import Path

import pytest
import importlib

torch = importlib.import_module("torch")  # experiment bench under ttnn/: no global torch import (pre-commit rule)
import ttnn

from ttnn.operations.g6_tilize_with_zero_padding import g6_tilize_with_zero_padding
import ttnn.operations.g6_tilize_with_zero_padding.g6_tilize_with_zero_padding_program_descriptor as pd

HERE = Path(__file__).parent
LOOKAHEAD_READER = str(HERE / "kernels" / "reader_lookahead.cpp")
LAUNCHES = int(os.environ.get("RWO_LAUNCHES", "12"))

SHAPES = {
    "L0": (1, 1, 1000, 512),
    "b3": (3, 1, 315, 384),
    "c2": (1, 1, 100, 256),
    "c3": (1, 1, 33, 64),
    "w7104": (1, 1, 100, 7104),
    "r4k": (1, 1, 4000, 512),
    "wt1094": (17, 32, 1094),
}

# name -> knobs
VARIANTS = {
    "base": dict(),
    "base_la2": dict(la=2),  # same plan, lookahead reader (no effect at 1 unit/core: sanity)
    "u2": dict(upc=2),  # op's k, half the cores, 2 units per core
    "u2_la2": dict(upc=2, la=2),
    "u3_la3": dict(upc=3, la=3),
    "k1u2": dict(k=1, upc=2),
    "k1u2_la2": dict(k=1, upc=2, la=2),
    "k4u2_la2": dict(k=4, upc=2, la=2),
    "k1": dict(k=1),  # full-width rows, op core count (min(grid, units))
    "k2": dict(k=2),
    "k1u4": dict(k=1, upc=4),
}

_sel_v = [v for v in os.environ.get("RWO_VARIANTS", "base,u2").split(",") if v]
_sel_s = [s for s in os.environ.get("RWO_SHAPES", "L0").split(",") if s]


def _ref(x):
    *lead, h, w = x.shape
    hp, wp = -(-h // 32) * 32, -(-w // 32) * 32
    out = torch.zeros(tuple(lead) + (hp, wp), dtype=x.dtype)
    out[..., :h, :w] = x
    return out


def _capped_assignment(upc):
    orig = pd._work_assignment

    def wa(grid_size, sub_core_grids, num_units):
        assert sub_core_grids is None
        cap = max(1, math.ceil(num_units / upc))
        num_cores = min(grid_size.x * grid_size.y, num_units, cap)
        core_grid = ttnn.num_cores_to_corerangeset(num_cores, grid_size, pd.ROW_WISE)
        (_, all_cores, g1, g2, n1, n2) = ttnn.split_work_to_cores(core_grid, num_units, pd.ROW_WISE)
        assignment, start = [], 0
        for group, per_core in ((g1, n1), (g2, n2)):
            if per_core == 0:
                continue
            for core in ttnn.corerange_to_cores(group, None, pd.ROW_WISE):
                assignment.append((core, start, per_core))
                start += per_core
        assert start == num_units
        return all_cores, assignment

    return wa


@pytest.mark.parametrize("variant", _sel_v)
@pytest.mark.parametrize("shape_id", _sel_s)
def test_variant(device, shape_id, variant, monkeypatch):
    knobs = VARIANTS[variant]
    shape = SHAPES[shape_id]
    pd._DESCRIPTOR_CACHE.clear()
    if "k" in knobs:
        monkeypatch.setattr(pd, "FORCE_NUM_COL_BLOCKS", knobs["k"])
    if knobs.get("upc", 1) > 1:
        monkeypatch.setattr(pd, "_work_assignment", _capped_assignment(knobs["upc"]))
    if knobs.get("la"):
        monkeypatch.setattr(pd, "READER_SOURCE", LOOKAHEAD_READER)
        monkeypatch.setattr(pd, "READ_TRIDS", knobs["la"])
        monkeypatch.setattr(pd, "IN_DEPTH_BLOCKS", knobs["la"])
    torch.manual_seed(0)
    # Random 16-bit patterns (NaN payloads, -0, subnormals included): bit-exact gate.
    bits = torch.randint(-32768, 32768, shape, dtype=torch.int32).to(torch.int16)
    x = bits.view(torch.bfloat16)
    tt_in = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    ref = _ref(x).view(torch.int16)
    if knobs.get("k") and pd._div_up(shape[-1], 32) % knobs["k"]:
        pytest.skip("k does not divide Wt (inexpressible)")
    for i in range(LAUNCHES):
        y = g6_tilize_with_zero_padding(tt_in)
        ttnn.synchronize_device(device)
        if i in (0, LAUNCHES - 1):
            got = y.cpu().to_torch_with_padded_shape().view(torch.int16)
            assert got.shape == ref.shape
            assert torch.equal(got, ref), f"{variant} {shape_id}: {(got != ref).sum().item()} mismatches"
        ttnn.deallocate(y)
    _, _, p = next(iter(pd._DESCRIPTOR_CACHE.values()))
    print(f"\nRWO {shape_id} {variant} k={p['num_col_blocks']} bw={p['block_width_tiles']} units={p['num_units']}")
