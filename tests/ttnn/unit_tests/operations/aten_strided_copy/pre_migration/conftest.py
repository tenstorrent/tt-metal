# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_strided_copy pre-migration suite.

The suite runs on the one-chip, function-scoped `device` fixture of the root conftest (a fresh program cache per test,
which the cache-sequence tests rely on). This directory's `device_params` adds a trace region to it, so the trace
replay of test_aten_strided_copy_output_tensor.py runs instead of skipping.
"""

import pytest

TRACE_REGION_SIZE = 4 * 1024 * 1024


@pytest.fixture(scope="function")
def device_params(request):
    params = dict(getattr(request, "param", {}))
    params.setdefault("trace_region_size", TRACE_REGION_SIZE)
    return params
