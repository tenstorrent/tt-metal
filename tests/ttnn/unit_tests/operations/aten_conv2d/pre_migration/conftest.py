# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_conv2d pre-migration specs.

The operation runs on one chip: every spec uses the root conftest's ``device``. The acceptance suite and the golden
cut open it once per module (``use_module_device``); the other specs (the output-tensor spec's trace replay, the
host-perf spec) take the function-scoped one, which this directory opens with a trace region.
"""

import pytest

TRACE_REGION_SIZE = 8 * 1024 * 1024


@pytest.fixture
def device_params(request):
    """The root conftest's ``device_params``, plus a trace region for the function-scoped ``device``. A module on
    ``use_module_device`` keeps an empty dict (the root fixture refuses both together)."""
    params = dict(getattr(request, "param", {}))
    if request.node.get_closest_marker("use_module_device") is None:
        params.setdefault("trace_region_size", TRACE_REGION_SIZE)
    return params
