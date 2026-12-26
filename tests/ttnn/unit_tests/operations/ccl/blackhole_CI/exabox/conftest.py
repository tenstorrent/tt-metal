# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import torch
from loguru import logger

import ttnn
from tests.ttnn.requires_device import skip_items_unless_mesh_device
from tt_py_test_utils_common.device_params import get_updated_device_params
from tt_py_test_utils_common.metal_env_provider import fabric_request


def pytest_collection_modifyitems(config, items):
    skip_items_unless_mesh_device(
        items,
        os.path.dirname(os.path.abspath(__file__)),
        "Exabox tests require MESH_DEVICE to be set",
    )


@pytest.fixture(scope="function")
def mesh_device(request, device_params, metal_env_provider):
    """Exabox mesh device fixture for multi-galaxy configurations (DUAL_BH / QUAD_BH).

    Takes mesh shape from request.param (e.g. (16, 4) or (32, 4)) and handles
    fabric config, dispatch core axis, and torch thread restoration for MPI envs.
    """
    env = metal_env_provider.env(
        fabric_request(
            device_params.get("fabric_config"),
            reliability_mode=ttnn.FabricReliabilityMode.STRICT_SYSTEM_HEALTH_SETUP_MODE,
        )
    )
    request.node.pci_ids = list(range(env.get_num_pcie_devices()))

    try:
        param = request.param
    except (ValueError, AttributeError):
        param = ttnn._ttnn.multi_device.SystemMeshDescriptor(env).shape().mesh_size()

    if isinstance(param, tuple):
        assert len(param) == 2
        num_devices_requested = param[0] * param[1]
        if not ttnn.using_distributed_env() and num_devices_requested > env.get_num_available_devices():
            pytest.skip("Requested more devices than available. Test not applicable for machine")
        mesh_shape = ttnn.MeshShape(*param)
    else:
        if not ttnn.using_distributed_env() and param > env.get_num_available_devices():
            pytest.skip("Requested more devices than available. Test not applicable for machine")
        mesh_shape = ttnn.MeshShape(1, param)

    device_params.setdefault("dispatch_core_axis", ttnn.DispatchCoreAxis.COL)
    updated_device_params = get_updated_device_params(device_params, env)
    updated_device_params.pop("fabric_config", None)

    mesh_device = ttnn.open_mesh_device(mesh_shape=mesh_shape, env=env, **updated_device_params)

    # MPI_Init_thread sets OpenMP threads to 1; restore for torch reference computations
    if ttnn.using_distributed_env():
        num_torch_threads = max(1, os.cpu_count())
        logger.info(f"Restoring torch num_threads to {num_torch_threads}")
        torch.set_num_threads(num_torch_threads)

    logger.debug(f"Exabox mesh device with {mesh_device.get_num_devices()} devices created, shape {mesh_device.shape}")
    yield mesh_device

    try:
        for submesh in mesh_device.get_submeshes():
            ttnn.close_mesh_device(submesh)
        ttnn.close_mesh_device(mesh_device)
    finally:
        del mesh_device
