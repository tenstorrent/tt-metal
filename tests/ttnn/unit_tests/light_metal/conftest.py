# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0


from types import ModuleType
from loguru import logger
import pytest
import ttnn

from tt_py_test_utils_common.metal_env_provider import open_single_device


# A fixture for device reset. Borrows same logic to close and open device from device fixture.
# Useful if test needs to reset device in middle (ie. between capture and replay of light metal binary)
@pytest.fixture(scope="function")
def reset_device(request, device_params, metal_env_provider):
    def _reset_device(device):
        """Closes and reopens the device to ensure a fresh state."""
        ttnn.close_device(device)

        # Reopen a new device instance
        device_id = request.config.getoption("device_id")
        new_device, request.node.pci_ids = open_single_device(metal_env_provider, device_id, device_params)
        ttnn.SetDefaultDevice(device)
        return new_device

    yield _reset_device  # Provides function to test
