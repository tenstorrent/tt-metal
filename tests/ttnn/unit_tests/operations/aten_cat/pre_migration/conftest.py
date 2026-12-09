# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_cat pre-migration suite.

- Every test in this directory gets the root ``device`` fixture as one module-scoped chip opened with a trace region
  (``use_module_device``): ``test_aten_cat_output_tensor.py`` replays a captured call, and the cache tests clear the
  program cache themselves, so sharing the chip within a module is safe.
- ``aten_cat_op`` for the sibling files (``test_golden_cut.py``): the route-selection fixture written into
  ``test_acceptance.py``, loaded from that file, so every acceptance file calls the operation through the same
  selection and the same native-route guard. ``test_acceptance.py`` uses its own definition (a module fixture
  shadows this one).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TRACE_REGION_SIZE = 8 * 1024 * 1024


def _load_route_head():
    path = HERE / "test_acceptance.py"
    spec = importlib.util.spec_from_file_location("_aten_cat_pre_migration_route", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


aten_cat_op = _load_route_head().aten_cat_op


def pytest_collection_modifyitems(items):
    for item in items:
        if Path(str(item.fspath)).resolve().parent == HERE:
            item.add_marker(pytest.mark.use_module_device({"trace_region_size": TRACE_REGION_SIZE}))
