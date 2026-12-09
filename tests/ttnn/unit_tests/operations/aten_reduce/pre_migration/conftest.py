# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_reduce pre-migration suite.

Every test here runs on the root conftest's one-chip ``device`` fixture. ``test_acceptance.py`` and
``test_golden_cut.py`` mark ``use_module_device`` (one device per module, opened with no ``device_params``; each cache
test clears the program cache before it counts). The other files take the function-scoped device, and this conftest
gives that one a trace region: ``test_aten_reduce_output_tensor.py`` captures and replays a call, which needs one.
"""

import pytest

# Bytes of DRAM reserved for traces. One captured aten_reduce call is a single program dispatch (a few KiB of
# commands); 4 MiB leaves room for every call the replay test captures.
TRACE_REGION_SIZE = 4 * 1024 * 1024


@pytest.fixture(scope="function")
def device_params(request):
    params = dict(getattr(request, "param", {}))
    if request.node.get_closest_marker("use_module_device") is None:  # it takes no device_params
        params.setdefault("trace_region_size", TRACE_REGION_SIZE)
    return params
