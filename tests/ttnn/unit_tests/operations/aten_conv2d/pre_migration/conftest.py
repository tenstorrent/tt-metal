# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_conv2d pre-migration suite.

aten_conv2d runs on one chip: every file here opens the root conftest's function-scoped ``device``. This directory's
``device_params`` gives that device a trace region, which the output-tensor file's trace-replay test needs (one
aten_conv2d call is one program: a few hundred KB of dispatch commands at most).
"""

import pytest

TRACE_REGION_SIZE = 8 * 1024 * 1024


@pytest.fixture
def device_params(request):
    params = dict(getattr(request, "param", {}))
    params.setdefault("trace_region_size", TRACE_REGION_SIZE)
    return params
