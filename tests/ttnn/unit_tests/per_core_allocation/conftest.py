# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Local conftest that enables HYBRID allocator mode for all tests in this directory.
The env var is set before the MetalEnv is requested, which takes the allocator mode from it when created, and
restored on teardown.
"""

import pytest
import ttnn

from conftest import open_single_device
from tt_py_test_utils_common.metal_env_provider import HYBRID_ALLOCATOR_ENV


@pytest.fixture(scope="module")
def device(request, metal_env_provider):
    """Module-scoped device with HYBRID allocator mode enabled via env var."""
    with pytest.MonkeyPatch.context() as env_vars:
        env_vars.setenv(HYBRID_ALLOCATOR_ENV, "1")

        original_default_device = ttnn.GetDefaultDevice()

        device_id = request.config.getoption("device_id")
        device, _ = open_single_device(metal_env_provider, device_id, {})
        ttnn.SetDefaultDevice(device)

        yield device

        ttnn.SetDefaultDevice(original_default_device)
        ttnn.close_device(device)


def _width_sharded_config(grid_start, grid_end, shard_shape):
    """Width-sharded L1 memory config over the inclusive core grid grid_start..grid_end."""
    core_ranges = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*grid_start), ttnn.CoreCoord(*grid_end))])
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(core_ranges, list(shard_shape), ttnn.ShardOrientation.ROW_MAJOR),
    )


# Both test files here build width-sharded L1 configs differing only in whether per-core
# allocation is requested. Exposed as two factories rather than one taking a boolean, so a call
# site says which kind it is building.


@pytest.fixture(scope="module")
def lockstep_width_sharded_config():
    """Factory (grid_start, grid_end, shard_shape) -> ordinary lockstep-allocated config."""
    return _width_sharded_config


@pytest.fixture(scope="module")
def per_core_width_sharded_config():
    """Factory (grid_start, grid_end, shard_shape) -> config requesting per-core L1 allocation."""

    def build(grid_start, grid_end, shard_shape):
        mem_config = _width_sharded_config(grid_start, grid_end, shard_shape)
        mem_config.experimental_set_per_core_allocation(True)
        return mem_config

    return build


@pytest.fixture(scope="function")
def per_core_mesh_device(monkeypatch, metal_env_provider):
    """Single-device 1x1 mesh with HYBRID allocator mode.

    A mesh_mapper is what selects the on-device construction branch in
    create_tt_tensor_from_host_data; the single-device path sends any sharded config to host
    via is_data_transformation_required. Tests that need that branch therefore need a mesh,
    but not more than one device -- unlike `mesh_device` below, which requires two.
    """
    monkeypatch.setenv(HYBRID_ALLOCATOR_ENV, "1")
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 1), env=metal_env_provider.env())
    yield mesh
    ttnn.close_mesh_device(mesh)


@pytest.fixture(scope="function")
def mesh_device(monkeypatch, metal_env_provider):
    """Function-scoped mesh device with HYBRID allocator mode for multi-device tests."""
    monkeypatch.setenv(HYBRID_ALLOCATOR_ENV, "1")
    metal_env = metal_env_provider.env()

    num_devices = metal_env.get_num_available_devices()
    if num_devices < 2:
        pytest.skip("Multi-device per-core allocation tests require at least 2 devices")
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, min(num_devices, 2)), env=metal_env)
    yield mesh
    ttnn.close_mesh_device(mesh)
