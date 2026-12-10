# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_group_norm pre-migration suite.

test_acceptance.py and test_golden_cut.py open one device per module (``use_module_device`` with a trace region).
The function-scoped ``device`` of the other files here (test_aten_group_norm_output_tensor.py, whose trace replay
needs a trace region, and the host-perf spec) is opened with the same trace region through ``device_params``.
"""

import importlib.util
import os
import sys

import pytest


def _gn_common():
    name = "aten_group_norm_pre_migration_gn_common"
    if name not in sys.modules:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gn_common.py")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


@pytest.fixture(scope="function")
def device_params(request):
    params = dict(getattr(request, "param", {}))
    # A module-scoped device takes its parameters from its marker, and the root fixture refuses non-empty
    # device_params next to it.
    if request.node.get_closest_marker("use_module_device") is None:
        params.setdefault("trace_region_size", _gn_common().TRACE_REGION_SIZE)
    return params
