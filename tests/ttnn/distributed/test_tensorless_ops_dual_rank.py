# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ops with no tensor among their arguments on a 1x4 mesh that two ranks co-own, two chips per rank.

A creation op (``moreh_full``, ``moreh_full_like``, ``rand``) has no tensor coordinates to launch on, so it runs on the
whole mesh: each rank on the chips it drives. Every one of those chips must hold the op's output, on both ranks: the
rank that does not own the mesh's first chip, and the second chip of the rank that does.

Launch on one Blackhole host:

    tt-run --mesh-graph-descriptor tests/ttnn/distributed/config/bh_1x4_dual_rank_mesh_graph_descriptor.textproto \\
        --hosts "$(hostname)" pytest tests/ttnn/distributed/test_tensorless_ops_dual_rank.py
"""

import pytest
import torch

import ttnn
from tt_py_test_utils_common.metal_env_provider import fabric_request

MESH_SHAPE = (1, 4)
SHAPE = [1, 1, 32, 64]
POISON = -7.0  # outside every value an op below writes


@pytest.fixture(scope="module")
def co_owned_mesh(metal_env_provider):
    if not ttnn.using_distributed_env():
        pytest.skip("Requires two ranks that co-own a 1x4 mesh; launch with tt-run")
    env = metal_env_provider.env(
        fabric_request(
            ttnn.FabricConfig.FABRIC_2D, reliability_mode=ttnn.FabricReliabilityMode.STRICT_SYSTEM_HEALTH_SETUP_MODE
        )
    )
    mesh_device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*MESH_SHAPE), env=env)
    try:
        assert int(ttnn.distributed_context_get_size()) == 2
        local = sorted((coord[0], coord[1]) for coord in mesh_device.get_view().get_local_mesh_coord_range())
        assert len(local) == 2, f"each rank drives two chips of the 1x4 mesh, this one {local}"
        yield mesh_device, local
    finally:
        ttnn.close_mesh_device(mesh_device)


@pytest.fixture(autouse=True)
def ranks_in_lockstep(co_owned_mesh):
    """Every test ends with a barrier, here rather than in the test: a rank that fails an assertion skips the rest of
    its test, and a barrier of the test's own would leave the other rank waiting in it. Nothing else in a test is a
    collective, so a rank whose op fails cannot leave the other waiting anywhere but here."""
    yield
    ttnn.distributed_context_barrier()


def _poison(mesh_device):
    """A tensor of POISON on every chip this rank drives, of the size the ops below allocate. Freed just before an op,
    its buffer is where the op's output lands, so a chip the op skips reads back POISON rather than an earlier run's
    output."""
    return ttnn.from_torch(torch.full(SHAPE, POISON), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)


def _local_shards(device_tensor, local):
    """Each of this rank's chips' shard of ``device_tensor``, read from the device alone (no collective)."""
    shards = ttnn.cpu_shards(device_tensor, [ttnn.MeshCoordinate(*coord) for coord in local])
    return {coord: ttnn.to_torch(shard).float() for coord, shard in zip(local, shards)}


def test_moreh_full_fills_every_local_chip(co_owned_mesh):
    mesh_device, local = co_owned_mesh
    ttnn.deallocate(_poison(mesh_device))
    tensor = ttnn.moreh_full(SHAPE, 3.5, mesh_device)
    for coord, shard in _local_shards(tensor, local).items():
        torch.testing.assert_close(
            shard, torch.full(SHAPE, 3.5), rtol=0, atol=0, msg=lambda text, coord=coord: f"chip {coord}: {text}"
        )
    ttnn.deallocate(tensor)


def test_moreh_full_like_fills_every_local_chip(co_owned_mesh):
    mesh_device, local = co_owned_mesh
    poison = _poison(mesh_device)
    source = ttnn.from_torch(torch.zeros(SHAPE), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh_device)
    ttnn.deallocate(poison)
    tensor = ttnn.moreh_full_like(source, -2.0)
    for coord, shard in _local_shards(tensor, local).items():
        torch.testing.assert_close(
            shard, torch.full(SHAPE, -2.0), rtol=0, atol=0, msg=lambda text, coord=coord: f"chip {coord}: {text}"
        )
    ttnn.deallocate(tensor)
    ttnn.deallocate(source)


def test_rand_fills_every_local_chip(co_owned_mesh):
    mesh_device, local = co_owned_mesh
    previous = None
    for seed in (7, 8):  # the second call hits the program cache (the seed is not part of its key)
        ttnn.deallocate(_poison(mesh_device))
        tensor = ttnn.rand(SHAPE, mesh_device, low=2.0, high=3.0, seed=seed)
        shards = _local_shards(tensor, local)
        for coord, shard in shards.items():
            assert torch.all((shard >= 2.0) & (shard <= 3.0)), f"seed {seed}, chip {coord}: values outside [2, 3]"
            assert shard.std() > 0.1, f"seed {seed}, chip {coord}: not random (std {float(shard.std()):.3f})"
        # Unsharded, every chip draws from the same seed.
        first, second = (shards[coord] for coord in local)
        assert torch.equal(first, second), f"seed {seed}: the chips {local} drew different values"
        assert previous is None or not torch.equal(first, previous), "another seed drew the same values"
        previous = first
        ttnn.deallocate(tensor)
