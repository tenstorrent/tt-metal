# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""TEN-52: Galaxy TP asynchronous all-reduce parity."""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tt.sparse_moe import fabric2d_router_config
from models.demos.qwen38_flash_next.tt.tp_async_reduce import TPAsyncReducer

HIDDEN_SIZES = [128, 1024, 4096]


@parametrize_galaxy()
@pytest.mark.parametrize("hidden", HIDDEN_SIZES)
def test_async_tp_all_reduce_galaxy(mesh_device, hidden):
    _check_async_tp_all_reduce(mesh_device, hidden)


@parametrize_galaxy(fabric_router_config=fabric2d_router_config())
@pytest.mark.parametrize("hidden", HIDDEN_SIZES)
def test_async_tp_all_reduce_galaxy_fabric2d_payload(mesh_device, hidden):
    """The same parity with the larger fabric packets the sparse MoE's fabric-2D dispatch / combine need: the router
    config applies to every collective while the mesh is open."""
    _check_async_tp_all_reduce(mesh_device, hidden)


def _check_async_tp_all_reduce(mesh_device, hidden):
    if tuple(mesh_device.shape) != (8, 4):
        pytest.skip("Requires Galaxy 8x4 mesh")

    reducer = TPAsyncReducer(
        mesh_device,
        hidden=hidden,
        tp_axis=1,
        enabled=True,
    )

    for step in range(20):
        # Distinct values on each TP column and DP row.
        torch.manual_seed(1000 + step)
        host = torch.randn(
            8,
            4,
            1,
            hidden,
            dtype=torch.bfloat16,
        )

        partial = ttnn.from_torch(
            host,
            device=mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                mesh_device,
                dims=(0, 1),
                mesh_shape=(8, 4),
            ),
        )

        expected = ttnn.all_reduce(
            partial,
            cluster_axis=1,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        actual = reducer.reduce(partial, decode=True)

        expected_devices = ttnn.get_device_tensors(expected)
        actual_devices = ttnn.get_device_tensors(actual)

        assert len(expected_devices) == len(actual_devices) == 32

        for e, a in zip(expected_devices, actual_devices):
            e_cpu = ttnn.to_torch(e).float()
            a_cpu = ttnn.to_torch(a).float()

            torch.testing.assert_close(
                a_cpu,
                e_cpu,
                atol=0.05,
                rtol=0.05,
            )

        ttnn.deallocate(actual)
        ttnn.deallocate(expected)
        ttnn.deallocate(partial)
