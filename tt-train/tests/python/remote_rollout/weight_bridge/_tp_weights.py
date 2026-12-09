# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Weights of a [1, N] TP mesh for the two-rank bridge tests: sharded on dim 2, sharded on dim 3, and replicated."""

from __future__ import annotations

import math

import torch
import ttnn

# key -> (whole shape, sharded dim or None); every shard stays tile-aligned for N <= 4.
SPECS = {"tp.rows": ((1, 1, 128, 64), 2), "tp.cols": ((1, 1, 64, 128), 3), "tp.norm": ((1, 1, 32, 64), None)}


def num_visible_devices() -> int:
    return math.prod(ttnn._ttnn.multi_device.SystemMeshDescriptor().shape())


def open_mesh(num_command_queues: int = 1):
    """Open this rank's [1, N] mesh. Set fabric each time: a closed mesh leaves it disabled, and both ranks must agree."""
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D)
    return ttnn.open_mesh_device(ttnn.MeshShape(1, num_visible_devices()), num_command_queues=num_command_queues)


def whole_tensors(version: int) -> dict:
    """Values below 256, so bfloat16 holds them exactly; each version has different values."""
    return {
        key: ((torch.arange(math.prod(shape)) % 128 + 128 * version) % 256).reshape(shape).to(torch.bfloat16)
        for key, (shape, _) in SPECS.items()
    }


def upload(mesh, version: int) -> dict:
    out = {}
    for key, value in whole_tensors(version).items():
        dim = SPECS[key][1]
        mapper = (
            ttnn.ReplicateTensorToMesh(mesh)
            if dim is None
            else ttnn.ShardTensor2dMesh(mesh, dims=(None, dim), mesh_shape=mesh.shape)
        )
        out[key] = ttnn.from_torch(
            value,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
        )
    return out


def check(received: dict, version: int, num_devices: int) -> None:
    """Every device holds its chunk of each sharded key and the whole replicated key, with the matching label."""
    assert sorted(received) == sorted(SPECS)
    for key, value in whole_tensors(version).items():
        dim = SPECS[key][1]
        tensor = received[key]
        dims = [p.dim for p in tensor.tensor_topology().placements() if isinstance(p, ttnn.PlacementShard)]
        assert dims == ([] if dim is None else [dim]), (key, tensor.tensor_topology().placements())
        chunks = [value] * num_devices if dim is None else torch.chunk(value, num_devices, dim=dim)
        for d, chunk in enumerate(chunks):
            got = ttnn.to_torch(ttnn.get_device_tensors(tensor)[d])
            assert torch.equal(got, chunk), (version, key, d)
