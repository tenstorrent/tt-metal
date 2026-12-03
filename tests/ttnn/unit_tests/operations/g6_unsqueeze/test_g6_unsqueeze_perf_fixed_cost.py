# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 3 perf lamp: per-kernel fixed cost. Run under `run_safe_pytest.sh --profile`.
Every case issues exactly one device dispatch, in parametrize order, so CSV row i is case i.

- test_perf_fixed_cost: the op at the default plan (zones off, then on), repeated REPEATS times per shape for a median.
  W=3520 is 110 tiles = 1 tile per core on the full 11x10 grid (the p1 regime -- one tile per core --
  above the 32-tile perf floor); W=14080 is 440 tiles = 4 per core.
- test_perf_empty_kernel_floor: a no-op NCRISC + BRISC kernel pair with the same two CBs on the same
  core set, i.e. the launch floor the op cannot go below.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_unsqueeze import g6_unsqueeze
import ttnn.operations.g6_unsqueeze.g6_unsqueeze_program_descriptor as g6u_pd

REPEATS = 5
SHAPES = [3520, 14080]


def _input(device, w):
    x = torch.randn((1, w), dtype=torch.float32)
    tt_x = ttnn.from_torch(
        x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    return x, tt_x


@pytest.mark.parametrize("rep", range(REPEATS))
@pytest.mark.parametrize("w", SHAPES)
@pytest.mark.parametrize("zones", [False, True], ids=["nozones", "zones"])
def test_perf_fixed_cost(device, monkeypatch, zones, w, rep):
    """zones=True re-enables the per-stage DeviceZones (PROFILE_ZONES) to price them and to give the
    per-stage breakdown; zones=False is the shipped build."""
    monkeypatch.setattr(g6u_pd, "PROFILE_ZONES", zones)
    x, tt_x = _input(device, w)
    got = ttnn.to_torch(g6_unsqueeze(tt_x, -1))
    assert torch.equal(got.contiguous().view(torch.int32), x.unsqueeze(-1).contiguous().view(torch.int32))


@pytest.mark.parametrize("rep", range(REPEATS))
@pytest.mark.parametrize("w", SHAPES)
def test_perf_empty_kernel_floor(device, tmp_path, w, rep):
    _, tt_x = _input(device, w)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, w, 1]), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    pd = g6u_pd.create_program_descriptor(tt_x, out)
    empty = tmp_path / "g6u_empty_kernel.cpp"
    empty.write_text('#include "api/dataflow/dataflow_api.h"\nvoid kernel_main() {}\n')
    for k in pd.kernels:
        k.kernel_source = str(empty)
    ttnn.generic_op([tt_x, out], pd)
    ttnn.synchronize_device(device)
