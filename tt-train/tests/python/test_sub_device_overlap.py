# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The example in docs/SUB_DEVICES.md on a 1x2 mesh: the current sub-device reaches ttnn's collectives and matmuls.
tests/core/sub_devices_test.cpp measures the overlap."""

from __future__ import annotations

import pytest
import torch

import ttnn
import ttml

pytestmark = pytest.mark.requires_device


@pytest.fixture(scope="module")
def device(fresh_device_mesh):
    with fresh_device_mesh((1, 2), what="gathers across two devices"):
        yield ttml.autograd.AutoContext.get_instance().get_device()


def _to_device(values: torch.Tensor, device, mapper) -> ttnn.Tensor:
    return ttnn.from_torch(values, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, mesh_mapper=mapper)


def _per_device(tensor: ttnn.Tensor, device) -> torch.Tensor:
    """Each device's piece of `tensor`, stacked along the first dimension."""
    return ttnn.to_torch(tensor, mesh_composer=ttnn.ConcatMeshToTensor(device, dim=0)).float()


def test_gathers_beside_matmuls(device):
    generator = torch.Generator().manual_seed(0)
    # In bfloat16 from the start, so that the gathered values can be compared exactly.
    x_host = torch.randn(1, 1, 2048, 4096, generator=generator).to(torch.bfloat16)
    a_host = torch.randn(1, 1, 1024, 2048, generator=generator).to(torch.bfloat16)
    b_host = torch.randn(1, 1, 2048, 2048, generator=generator).to(torch.bfloat16)
    # Made before the split is loaded, so the device may tilize them on its whole grid.
    x = _to_device(x_host, device, ttnn.ShardTensorToMesh(device, dim=3))
    a = _to_device(a_host, device, ttnn.ReplicateTensorToMesh(device))
    b = _to_device(b_host, device, ttnn.ReplicateTensorToMesh(device))
    # The same matmul on the same cores without a split, for reference.
    grid = device.compute_with_storage_grid_size()
    product = _per_device(ttnn.matmul(a, b, core_grid=ttnn.CoreGrid(x=grid.x - 2, y=grid.y)), device)

    ctx = ttml.autograd.AutoContext.get_instance()
    # Sub-device 0 gets every Tensix column but the last two, and sub-device 1 the last two.
    first_columns = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 3, grid.y - 1))
    last_columns = ttnn.CoreRange(ttnn.CoreCoord(grid.x - 2, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))
    ctx.load_sub_devices([ttnn.CoreRangeSet([first_columns]), ttnn.CoreRangeSet([last_columns])])
    try:
        grid_size = ttml.core.current_grid_size(device)
        gathered, products = [], []
        for _ in range(8):
            with ttml.core.sub_device(1):
                gathered.append(
                    ttnn.all_gather(
                        x,
                        dim=3,
                        cluster_axis=1,
                        subdevice_id=ttml.core.current_sub_device(device),
                        sub_core_grids=ttml.core.current_cores(device),
                    )
                )
            for _ in range(2):
                products.append(ttnn.matmul(a, b, core_grid=ttnn.CoreGrid(x=grid_size.x, y=grid_size.y)))

        for output in gathered:
            for piece in _per_device(output, device):
                assert torch.equal(piece, x_host[0].float())
        for output in products:
            assert torch.equal(_per_device(output, device), product)
    finally:
        ctx.unload_sub_devices()
