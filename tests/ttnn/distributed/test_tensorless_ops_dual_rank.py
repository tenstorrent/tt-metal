# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ops without input tensors on a 1x4 mesh that two ranks co-own, two chips per rank.

A creation op (``moreh_full``, ``rand``) has no input tensor whose placement it could follow, so it runs on the whole
mesh: each rank on the chips it drives. Every one of those chips must hold the op's output, on both ranks, including
the rank that does not own the mesh's first chip.

Launch on one Blackhole host:

    tt-run --mesh-graph-descriptor tests/ttnn/distributed/config/bh_1x4_dual_rank_mesh_graph_descriptor.textproto \\
        --hosts "$(hostname)" pytest tests/ttnn/distributed/test_tensorless_ops_dual_rank.py
"""

import pytest
import torch

import ttnn

MESH_SHAPE = (1, 4)
SHAPE = [1, 1, 32, 64]


@pytest.fixture(scope="module")
def co_owned_mesh():
    if not ttnn.using_distributed_env():
        pytest.skip("Requires two ranks that co-own a 1x4 mesh; launch with tt-run")
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_2D)
    try:
        mesh_device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*MESH_SHAPE))
        try:
            assert int(ttnn.distributed_context_get_size()) == 2
            local = {(coord[0], coord[1]) for coord in mesh_device.get_view().get_local_mesh_coord_range()}
            assert len(local) == 2, f"each rank drives two chips of the 1x4 mesh, this one {sorted(local)}"
            yield mesh_device, local
        finally:
            ttnn.close_mesh_device(mesh_device)
    finally:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


@pytest.fixture(autouse=True)
def ranks_in_lockstep(co_owned_mesh):
    """Every test ends with a barrier, here rather than in the test: a rank that fails an assertion skips the rest of
    its test, and a barrier of the test's own would leave the other rank waiting in it."""
    yield
    ttnn.distributed_context_barrier()


def _local_shards(device_tensor):
    """The shard of every chip this rank drives, read back to the host, keyed by mesh coordinate."""
    readback = ttnn.from_device(device_tensor)
    buffer = readback.host_buffer()
    coords = [(row, col) for row in range(MESH_SHAPE[0]) for col in range(MESH_SHAPE[1])]
    # One entry per mesh coordinate, in row-major order; only this rank's chips hold data.
    shards = ttnn.get_device_tensors(readback)
    assert len(shards) == len(coords)
    return {
        coord: ttnn.to_torch(shard).float()
        for coord, shard in zip(coords, shards)
        if buffer.get_shard(ttnn.MeshCoordinate(*coord)) is not None
    }


def test_moreh_full_fills_every_local_chip(co_owned_mesh):
    mesh_device, local = co_owned_mesh
    tensor = ttnn.moreh_full(SHAPE, 3.5, mesh_device)
    shards = _local_shards(tensor)
    assert set(shards) == local
    for coord, shard in shards.items():
        torch.testing.assert_close(shard, torch.full(SHAPE, 3.5), rtol=0, atol=0, msg=f"chip {coord}")
    ttnn.deallocate(tensor)


def test_moreh_full_like_fills_every_local_chip(co_owned_mesh):
    mesh_device, local = co_owned_mesh
    source = ttnn.from_torch(torch.zeros(SHAPE), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    tensor = ttnn.moreh_full_like(source, -2.0)
    shards = _local_shards(tensor)
    assert set(shards) == local
    for coord, shard in shards.items():
        torch.testing.assert_close(shard, torch.full(SHAPE, -2.0), rtol=0, atol=0, msg=f"chip {coord}")
    ttnn.deallocate(tensor)
    ttnn.deallocate(source)


def test_rand_fills_every_local_chip(co_owned_mesh):
    mesh_device, local = co_owned_mesh
    tensor = ttnn.rand(SHAPE, mesh_device, low=2.0, high=3.0, seed=7)
    shards = _local_shards(tensor)
    assert set(shards) == local
    for coord, shard in shards.items():
        assert torch.all((shard >= 2.0) & (shard <= 3.0)), f"chip {coord}: values outside [2, 3]"
        assert shard.std() > 0.1, f"chip {coord}: not random (std {float(shard.std()):.3f})"
    ttnn.deallocate(tensor)
