# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures for the all_to_all_matmul tests.

a2amm_ring_mesh: the whole box as one 1x4 ring (FABRIC_2D_TORUS_XY, ring_device_params with a trace region), opened
once per test module. The accuracy modules bind their `mesh_device` to it, so the mesh is set up and torn down once per
module instead of once per test; the perf and stress modules keep the global function-scoped `mesh_device` (a fresh
mesh per case). Tests on the shared mesh free what they allocate and do not rely on a fresh program cache (the ones
that count cache entries clear it first).
"""

import pytest

TRACE_REGION_BYTES = 1 << 20


@pytest.fixture(scope="module")
def a2amm_ring_mesh(metal_env_provider):
    import ttnn
    from tests.ttnn.unit_tests.operations.experimental.all_to_all_matmul.test_all_to_all_matmul_bh import (
        MESH,
        ring_device_params,
    )
    from tt_py_test_utils_common.device_params import get_updated_device_params
    from tt_py_test_utils_common.metal_env_provider import fabric_request

    device_params = ring_device_params(trace_region_size=TRACE_REGION_BYTES)
    env = metal_env_provider.env(
        fabric_request(
            device_params["fabric_config"],
            reliability_mode=ttnn.FabricReliabilityMode.STRICT_INIT,
            router_config=device_params["fabric_router_config"],
        )
    )
    num_devices = MESH[0] * MESH[1]
    available = min(
        env.get_num_available_devices(), ttnn._ttnn.multi_device.SystemMeshDescriptor(env).shape().mesh_size()
    )
    if available != num_devices:
        pytest.skip(f"all_to_all_matmul tests need exactly {num_devices} devices, found {available}")

    params = get_updated_device_params(device_params, env)
    params.pop("require_exact_physical_num_devices", None)
    params.pop("fabric_config")
    params.pop("fabric_router_config")
    mesh_device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*MESH), env=env, **params)
    try:
        yield mesh_device
    finally:
        ttnn.close_mesh_device(mesh_device)


@pytest.fixture(autouse=True)
def _free_cached_semaphores():
    """Drop the ready_semaphore the call helpers made for a test, so every test starts from a fresh one."""
    yield
    from tests.ttnn.unit_tests.operations.experimental.all_to_all_matmul.test_all_to_all_matmul_bh import _SEMAPHORES

    _SEMAPHORES.clear()
