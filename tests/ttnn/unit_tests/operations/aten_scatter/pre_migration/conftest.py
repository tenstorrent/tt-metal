# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_scatter pre-migration suite.

The one-chip ``device`` fixture of the root conftest is used everywhere. Files that open it per test (the output-tensor
spec, the host-perf spec) get a trace region here, so ``test_a_traced_call_replays_exactly`` can capture a trace. Files
marked ``use_module_device`` (the acceptance suite, the golden cut) keep the root's empty ``device_params``: the root
refuses a module-scoped device together with non-empty ``device_params``.
"""

import pytest

TRACE_REGION_SIZE = 4 << 20  # bytes; one captured aten_scatter call needs far less


@pytest.fixture(scope="function")
def device_params(request):
    params = dict(getattr(request, "param", {}))
    if request.node.get_closest_marker("use_module_device") is None:
        params.setdefault("trace_region_size", TRACE_REGION_SIZE)
    return params
