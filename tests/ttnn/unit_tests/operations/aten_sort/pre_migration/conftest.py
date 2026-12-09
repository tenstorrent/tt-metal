# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_sort pre-migration suite (this directory only).

- The directory is put on ``sys.path`` so the suite's files share ``aten_sort_pm_helpers`` (pytest runs with
  ``--import-mode=importlib``, which adds no test directory to the path).
- Every module of this directory opens the one-chip ``device`` once (``use_module_device``) with a trace region:
  ``test_aten_sort_output_tensor.py`` replays a traced call. Tests that count program-cache entries clear the cache
  first, so the shared device's earlier programs never decide a count.
"""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# 8 MiB of DRAM for traces: one aten_sort dispatch (up to a full grid of reader / compute / writer kernels and their
# runtime arguments) needs a small fraction of it.
DEVICE_PARAMS = {"trace_region_size": 8 * 1024 * 1024}


def pytest_collection_modifyitems(config, items):
    for item in items:
        if Path(str(item.fspath)).resolve().parent != HERE:
            continue
        module = item.getparent(pytest.Module)
        if module is not None and module.get_closest_marker("use_module_device") is None:
            # On the module node, so the module-scoped device fixture sees the parameters too.
            module.add_marker(pytest.mark.use_module_device(DEVICE_PARAMS))
