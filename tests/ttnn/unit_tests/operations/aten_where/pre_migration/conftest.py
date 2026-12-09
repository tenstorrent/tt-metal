# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_where pre-migration suite.

- Device: every test of this directory but the host-perf spec uses the root ``device`` fixture on a module-scoped
  device (``use_module_device``). The output-tensor file's device has a trace region: its replay test captures a trace.
  The host-perf spec keeps the root function-scoped ``device`` (the driver runs each perf case in its own process).
- ``aten_where_op``: the route-selecting fixture of ``test_acceptance.py``, shared with the other files of this
  directory. The suite runs with ``--import-mode=importlib``, so a sibling test module cannot be imported by name; the
  file is loaded by path once, and its fixture is re-exported unchanged (``test_acceptance.py`` keeps its own).
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

_HERE = pathlib.Path(__file__).resolve().parent
_ROUTE_FILE = _HERE / "test_acceptance.py"
_PERF_FILE = "test_aten_where_host_perf.py"
_TRACE_FILE = "test_aten_where_output_tensor.py"

# Two or three traced calls of a few hundred cores' runtime args each; generous.
TRACE_REGION_SIZE = 8 * 1024 * 1024


def _load_route_module():
    spec = importlib.util.spec_from_file_location("aten_where_pre_migration_route", _ROUTE_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve string annotations through the module's sys.modules entry
    spec.loader.exec_module(module)
    return module


aten_where_op = _load_route_module().aten_where_op


def pytest_collection_modifyitems(config, items):
    for item in items:
        path = pathlib.Path(str(item.fspath)).resolve()
        if path.parent != _HERE or path.name == _PERF_FILE:
            continue
        if path.name == _TRACE_FILE:
            item.add_marker(pytest.mark.use_module_device({"trace_region_size": TRACE_REGION_SIZE}))
        else:
            item.add_marker(pytest.mark.use_module_device)
