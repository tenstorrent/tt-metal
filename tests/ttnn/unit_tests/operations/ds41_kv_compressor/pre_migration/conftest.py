# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the ds41_kv_compressor pre-migration suite.

The parent folder's conftest marks every item ``use_module_device`` (a module-scoped one-chip ``device`` with no
trace region). ``kvc_trace_device`` is the one chip opened with a trace region, for the output-tensor file's trace
replay test.
"""

import os
import sys

import pytest

# the suite's own torch reference (pm_kvc_reference.py) lives next to this file
sys.path.insert(0, os.path.dirname(__file__))

# In this tree the op is ported (NP.1): its entry ttnn.operations.ds41_kv_compressor.ds41_kv_compressor is the native
# C++ op ttnn.ds41_kv_compressor, so the suite runs the native route by default (source mode would hold the C++ op to
# the Python generic route's expectations: generic_op dispatches, Python-side refusals). An explicit
# TT_PRE_MIGRATION_MODE / _ENTRY (native_migrate's runs) still wins.
os.environ.setdefault("TT_PRE_MIGRATION_MODE", "native")
os.environ.setdefault("TT_PRE_MIGRATION_ENTRY", "ttnn:ds41_kv_compressor")

TRACE_REGION_SIZE = 8 * 1024 * 1024


@pytest.fixture(scope="module")
def kvc_trace_device(request):
    import ttnn

    device_id = request.config.getoption("device_id") or 0
    original_default_device = ttnn.GetDefaultDevice()
    device = ttnn.CreateDevice(device_id=device_id, trace_region_size=TRACE_REGION_SIZE)
    ttnn.SetDefaultDevice(device)
    yield device
    ttnn.SetDefaultDevice(original_default_device)
    ttnn.close_device(device)
