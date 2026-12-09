# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_layer_norm pre-migration suite.

The operation runs on one chip: every test here uses the root ``device`` fixture. This directory's ``device_params``
opens that device with a trace region (the trace-replay check of test_aten_layer_norm_output_tensor.py captures one
call), keeping any ``device_params`` a test passes through indirect parametrization.
"""

import pytest

TRACE_REGION_SIZE = 4 * 1024 * 1024  # bytes of DRAM; one call of the op is one program, a few KB of commands


@pytest.fixture
def device_params(request):
    params = dict(getattr(request, "param", {}))
    params.setdefault("trace_region_size", TRACE_REGION_SIZE)
    return params
