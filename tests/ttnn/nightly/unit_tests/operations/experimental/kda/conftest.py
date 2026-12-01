# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import pytest

from tt_py_test_utils_common.device_params import get_updated_device_params


@pytest.fixture(scope="module")
def mesh_device(request):
    """One mesh per test file, with the shape from
    @pytest.mark.parametrize("mesh_device", [(rows, cols)], indirect=True).

    Overrides the root mesh_device for this folder. The mesh opens with default device
    params and closes when the file ends. Fabric, a trace region and device_params are
    not supported yet; add them with the first test that needs them.
    """
    import ttnn

    request.node.pci_ids = ttnn.get_pcie_device_ids()
    rows, cols = request.param

    # As root mesh_device: a discovery failure fails setup; only a smaller system mesh skips.
    try:
        system_mesh_size = ttnn._ttnn.multi_device.SystemMeshDescriptor().shape().mesh_size()
    except Exception as e:
        raise RuntimeError(f"Could not query the system mesh descriptor: {e}") from e
    available = system_mesh_size if ttnn.using_distributed_env() else min(ttnn.get_num_devices(), system_mesh_size)
    if rows * cols > available:
        pytest.skip(f"Requested {rows}x{cols} devices; only {available} available")

    mesh_device = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(rows, cols), **get_updated_device_params({}))
    yield mesh_device
    ttnn.close_mesh_device(mesh_device)


@pytest.fixture
def isolated_program_cache(device):
    # Setup: give the test an enabled, empty program cache.
    device.disable_and_clear_program_cache()
    device.enable_program_cache()

    # Yield control to pytest to execute the test.
    yield

    # Teardown: remove programs created by the test and restore the enabled, empty state.
    device.disable_and_clear_program_cache()
    device.enable_program_cache()


@pytest.fixture
def zero_actual_start(device):
    from tests.ttnn.unit_tests.operations.experimental.kda.kda_test_utils import make_actual_start

    return make_actual_start(device, 0)
