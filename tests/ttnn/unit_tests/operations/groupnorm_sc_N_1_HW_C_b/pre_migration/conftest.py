# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the groupnorm_sc_N_1_HW_C_b pre-migration suite.

``device`` shadows the root fixture in this directory: the one chip the op runs on, opened once per test module (the
parent directory's conftest asks for module scope too) and with a trace region, which the replay test of
``test_groupnorm_sc_N_1_HW_C_b_output_tensor.py`` needs. Tests that count program-cache entries clear the cache first,
so module scope does not leak entries between them.

``_free_earlier_tensors`` (autouse) collects garbage before every test: a tensor an earlier test left in a reference
cycle (an expected error's traceback holds its frame's tensors) would otherwise keep its L1 buffer, and the op plans its
circular buffers around the L1 that live buffers leave, so a later case could see another plan than it does alone.
"""

import gc

import pytest
import ttnn

from tt_py_test_utils_common.device_params import get_updated_device_params

# One captured groupnorm call is a single program launch (its runtime args on up to the whole grid): far below this.
TRACE_REGION_SIZE = 8 * 1024 * 1024


@pytest.fixture(scope="module")
def _groupnorm_pre_migration_device(request):
    device_id = request.config.getoption("device_id")
    original_default = ttnn.GetDefaultDevice()
    dev = ttnn.CreateDevice(device_id=device_id, **get_updated_device_params({"trace_region_size": TRACE_REGION_SIZE}))
    ttnn.SetDefaultDevice(dev)
    yield dev
    ttnn.SetDefaultDevice(original_default)
    ttnn.close_device(dev)


@pytest.fixture
def device(request, _groupnorm_pre_migration_device):
    request.node.pci_ids = [ttnn.GetPCIeDeviceID(request.config.getoption("device_id"))]
    yield _groupnorm_pre_migration_device


@pytest.fixture(autouse=True)
def _free_earlier_tensors():
    gc.collect()
    yield
