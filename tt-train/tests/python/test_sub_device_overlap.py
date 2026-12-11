# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Collectives beside compute on a split, from Python: the example in docs/SUB_DEVICES.md, on a 1x2 mesh. The C++ tests
in tests/core/sub_devices_test.cpp show that this work overlaps; this test shows the Python placement reaches ttnn's
collectives and matmuls."""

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
    # The matmuls below on the same cores, without a split. A split changes where work runs, not what it computes.
    grid = device.compute_with_storage_grid_size()
    product = _per_device(ttnn.matmul(a, b, core_grid=ttnn.CoreGrid(x=grid.x - 2, y=grid.y)), device)

    ctx = ttml.autograd.AutoContext.get_instance()
    ctx.load_sub_devices(ttml.core.split_last_columns(device, 2))
    try:
        core_grid = ttml.core.compute_grid(device)
        gathered, products = [], []
        for _ in range(8):
            with ttml.core.sub_device(1):
                gathered.append(
                    ttnn.all_gather(
                        x,
                        dim=3,
                        cluster_axis=1,
                        subdevice_id=ttml.core.sub_device_id(device),
                        sub_core_grids=ttml.core.sub_core_grids(device),
                    )
                )
            for _ in range(2):
                products.append(ttnn.matmul(a, b, core_grid=ttnn.CoreGrid(x=core_grid.x, y=core_grid.y)))

        for output in gathered:
            for piece in _per_device(output, device):
                assert torch.equal(piece, x_host[0].float())
        for output in products:
            assert torch.equal(_per_device(output, device), product)
    finally:
        ctx.unload_sub_devices()
