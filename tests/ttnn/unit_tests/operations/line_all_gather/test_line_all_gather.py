# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for line_all_gather (frozen once committed): every device of every group must hold torch.cat of
its group's shards along dim, in group-position order, bit for bit (pure data movement: exact comparison)."""

import pytest
import torch
import ttnn

from ttnn.operations.line_all_gather import line_all_gather

_TORCH = {ttnn.bfloat16: torch.bfloat16, ttnn.bfloat8_b: torch.bfloat16, ttnn.float32: torch.float32}

SHAPES = [
    (1, 1, 32, 32),  # single tile
    (1, 1, 128, 256),  # multi-tile
    (1, 1, 96, 1408),  # non-square, odd tile rows
    (1, 1, 704, 512),  # model shard, multi-bank runs
]


def _run(mesh_device, shape, dtype, dim, cluster_axis, num_links):
    torch.manual_seed(42)
    rows, cols = tuple(mesh_device.shape)
    x = torch.randn((rows * cols, *shape[1:]), dtype=torch.float32).to(_TORCH[dtype])
    x = x.reshape(rows, cols, *shape[1:]).reshape(rows * shape[0], cols * shape[1], *shape[2:])
    tx = ttnn.from_torch(
        x,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=(0, 1), mesh_shape=(rows, cols)),
    )
    shards = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tx)]  # what each device holds (bfloat8_b included)
    out = line_all_gather(tx, dim=dim, cluster_axis=cluster_axis, num_links=num_links)
    G = (rows, cols)[cluster_axis]
    for idx, t in enumerate(ttnn.get_device_tensors(out)):
        r, c = divmod(idx, cols)
        members = [(p, c) for p in range(rows)] if cluster_axis == 0 else [(r, p) for p in range(cols)]
        want = torch.cat([shards[m * cols + n] for m, n in members], dim=dim)
        got = ttnn.to_torch(t)
        assert list(got.shape) == list(want.shape), f"device {(r, c)}: shape {list(got.shape)} != {list(want.shape)}"
        bad = int((got.float().view(torch.int32) != want.float().view(torch.int32)).sum())
        assert bad == 0, f"device {(r, c)}: {bad}/{got.numel()} elements differ ({G}-way gather, dim {dim})"


@pytest.mark.parametrize("mesh_shape", [(1, 4)])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32], ids=["bf16", "bf8b", "fp32"])
@pytest.mark.parametrize("dim", [2, 3])
def test_line_all_gather_axis1(mesh_shape, shape, dtype, dim, mesh_device):
    _run(mesh_device, shape, dtype, dim, cluster_axis=1, num_links=2)


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("num_links", [1, 2])
def test_line_all_gather_axis0(shape, dim, num_links, mesh_device):
    _run(mesh_device, shape, ttnn.bfloat8_b, dim, cluster_axis=0, num_links=num_links)
