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
def a2amm_ring_mesh():
    import ttnn
    from tests.ttnn.unit_tests.operations.experimental.all_to_all_matmul.test_all_to_all_matmul_bh import (
        MESH,
        ring_device_params,
    )
    from tt_py_test_utils_common.device_params import get_updated_device_params

    num_devices = MESH[0] * MESH[1]
    available = min(ttnn.get_num_devices(), ttnn._ttnn.multi_device.SystemMeshDescriptor().shape().mesh_size())
    if available != num_devices:
        pytest.skip(f"all_to_all_matmul tests need exactly {num_devices} devices, found {available}")

    params = get_updated_device_params(ring_device_params(trace_region_size=TRACE_REGION_BYTES))
    params.pop("require_exact_physical_num_devices", None)
    fabric_config = params.pop("fabric_config")
    fabric_router_config = params.pop("fabric_router_config")
    ttnn.set_fabric_config(
        fabric_config,
        ttnn.FabricReliabilityMode.STRICT_INIT,
        None,
        ttnn.FabricTensixConfig.DISABLED,
        ttnn.FabricUDMMode.DISABLED,
        ttnn.FabricManagerMode.DEFAULT,
        fabric_router_config,
    )
    mesh_device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*MESH), **params)
    try:
        yield mesh_device
    finally:
        ttnn.close_mesh_device(mesh_device)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


@pytest.fixture(autouse=True)
def _free_cached_resources():
    """Drop the resources the call helpers made for a test, so a shared mesh does not accumulate pinned L1 scratch."""
    yield
    from tests.ttnn.unit_tests.operations.experimental.all_to_all_matmul.test_all_to_all_matmul_bh import _RESOURCES

    _RESOURCES.clear()
