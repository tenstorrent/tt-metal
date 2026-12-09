# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_softmax pre-migration suite.

- This directory goes on ``sys.path`` so the suite's files share ``aten_softmax_pm_helpers`` (the repository runs
  pytest with ``--import-mode=importlib``, which does not add test directories to the path).
- ``device_params``: the root ``device`` fixture's parameters with a trace region by default.
  ``test_aten_softmax_output_tensor.py`` replays a captured call, which needs one; the operation itself runs on
  the one-chip ``device``.
"""

import sys
from pathlib import Path

import pytest

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

TRACE_REGION_BYTES = 16 * 1024 * 1024


@pytest.fixture(scope="function")
def device_params(request):
    params = dict(getattr(request, "param", {}))
    params.setdefault("trace_region_size", TRACE_REGION_BYTES)
    return params
