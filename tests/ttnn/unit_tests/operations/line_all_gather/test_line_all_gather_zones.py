# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Per-stage zone breakdown helper: runs the perf-focus case (or LAG_ZONE_SHAPE / LAG_ZONE_DIM / LAG_ZONE_DTYPE) a
few times so `scripts/run_safe_pytest.sh --profile --no-py-zones` captures the LAG-* zones; parse the device log with
perf_zones.py."""

import os

import pytest
import torch
import ttnn

from ttnn.operations.line_all_gather import line_all_gather

_DT = {"bf8b": ttnn.bfloat8_b, "bf16": ttnn.bfloat16, "fp32": ttnn.float32}


@pytest.mark.parametrize("mesh_shape", [(1, 4)])
def test_zones(mesh_shape, mesh_device):
    shape = tuple(int(v) for v in os.environ.get("LAG_ZONE_SHAPE", "1,1,1408,1536").split(","))
    dim = int(os.environ.get("LAG_ZONE_DIM", "2"))
    dtype = _DT[os.environ.get("LAG_ZONE_DTYPE", "bf8b")]
    torch.manual_seed(0)
    x = torch.randn((shape[0], 4 * shape[1], *shape[2:])).to(torch.bfloat16)
    tx = ttnn.from_torch(
        x,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=(0, 1), mesh_shape=(1, 4)),
    )
    for _ in range(int(os.environ.get("LAG_ZONE_CALLS", "4"))):
        out = line_all_gather(tx, dim=dim, cluster_axis=1, num_links=2)
        ttnn.synchronize_device(mesh_device)
        out.deallocate()
