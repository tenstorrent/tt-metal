# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ring topology on a box without a wrap link.

- test_ring_rejected_without_wrap: the public contract — Ring along an axis the fabric config does not wrap is a caller
  error (ValueError).
- test_ring_routed_wrap: the ring schedule's kernels (balanced halves on an even ring, both directions on every chip,
  the wrap hop) run on hardware with the test-only routed wrap: the fabric carries the wrap hop through the chips in
  between, on the other link plane. Exact comparison against torch.cat on every chip.
"""

import sys

import pytest
import torch
import ttnn

from ttnn.operations.line_all_gather import line_all_gather

lag_mod = sys.modules[line_all_gather.__module__]  # the module that owns the flag the op reads

_TORCH = {ttnn.bfloat16: torch.bfloat16, ttnn.bfloat8_b: torch.bfloat16, ttnn.float32: torch.float32}


def _input(mesh_device, shape, dtype, seed=5):
    torch.manual_seed(seed)
    rows, cols = tuple(mesh_device.shape)
    x = torch.randn((rows * shape[0], cols * shape[1], *shape[2:])).to(_TORCH[dtype])
    return ttnn.from_torch(
        x,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=(0, 1), mesh_shape=(rows, cols)),
    )


@pytest.mark.parametrize("mesh_shape", [(1, 4)])
def test_ring_rejected_without_wrap(mesh_shape, mesh_device, expect_error):
    tx = _input(mesh_device, (1, 1, 64, 64), ttnn.bfloat16)
    with expect_error(ValueError, "Ring"):
        line_all_gather(tx, dim=2, cluster_axis=1, topology=ttnn.Topology.Ring)


@pytest.mark.parametrize("mesh_shape", [(1, 4), (4, 1)], ids=["1x4_axis1", "4x1_axis0"])
@pytest.mark.parametrize(
    "shape,dtype,dim",
    [
        ((1, 1, 32, 32), ttnn.bfloat16, 2),
        ((1, 1, 256, 704), ttnn.bfloat8_b, 2),
        ((1, 1, 96, 1408), ttnn.bfloat8_b, 3),
        ((1, 1, 352, 64), ttnn.float32, 3),
    ],
    ids=["1tile_bf16_d2", "bf8b_d2", "bf8b_d3", "fp32_d3"],
)
def test_ring_routed_wrap(mesh_shape, shape, dtype, dim, mesh_device):
    cluster_axis = 1 if mesh_shape == (1, 4) else 0
    rows, cols = mesh_shape
    tx = _input(mesh_device, shape, dtype)
    shards = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tx)]
    want = torch.cat(shards, dim=dim)  # one group = the whole 1-D mesh, in mesh order
    lag_mod._TEST_ROUTED_WRAP = True
    try:
        outs = [
            line_all_gather(tx, dim=dim, cluster_axis=cluster_axis, topology=ttnn.Topology.Ring, num_links=1)
            for _ in range(2)
        ]  # twice: the counters must come back to 0
    finally:
        lag_mod._TEST_ROUTED_WRAP = False
    for out in outs:
        for i, t in enumerate(ttnn.get_device_tensors(out)):
            got = ttnn.to_torch(t)
            bad = int((got.float().view(torch.int32) != want.float().view(torch.int32)).sum())
            assert bad == 0, f"device {i}: {bad}/{got.numel()} elements differ"
