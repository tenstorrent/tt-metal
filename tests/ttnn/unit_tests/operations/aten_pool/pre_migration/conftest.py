# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_pool pre-migration suite.

aten_pool runs on one chip: every test here uses the root conftest's one-chip ``device`` fixture. This directory's
``device_params`` adds a trace region to it (test_aten_pool_output_tensor.py replays a captured call); a test that
parametrizes ``device_params`` itself keeps its own values.
"""

import pytest

TRACE_REGION_SIZE = 8 * 1024 * 1024


@pytest.fixture(scope="function")
def device_params(request):
    params = dict(getattr(request, "param", {}))
    params.setdefault("trace_region_size", TRACE_REGION_SIZE)
    return params
