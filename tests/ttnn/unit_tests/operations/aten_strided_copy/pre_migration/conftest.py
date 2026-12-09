# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_strided_copy pre-migration suite.

- This directory goes on sys.path, so the suite's files import their shared helper module
  (``aten_strided_copy_pm_cases``); pytest's --import-mode=importlib gives test directories no import path.
- ``device_params`` gives the root ``device`` fixture (one chip, function scope: every test starts from a fresh
  program cache) a trace region, which test_aten_strided_copy_output_tensor.py's trace replay needs. A test that
  parametrizes ``device_params`` itself keeps its own values.
"""

import pathlib
import sys

import pytest

_HERE = str(pathlib.Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

TRACE_REGION_SIZE = 4 << 20  # bytes; one traced call of the op records a single program's dispatch commands


@pytest.fixture(scope="function")
def device_params(request):
    params = dict(getattr(request, "param", {}))
    params.setdefault("trace_region_size", TRACE_REGION_SIZE)
    return params
