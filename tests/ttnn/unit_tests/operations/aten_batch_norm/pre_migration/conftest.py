# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_batch_norm pre-migration suite.

aten_batch_norm runs on one chip: every test here takes the root conftest's one-chip ``device`` fixture. The acceptance
files (and the driver's output-tensor file, whose trace-replay test needs a trace region) open it once per module with
a trace region, through the root conftest's ``use_module_device`` marker. The host-perf spec opens its device the usual
way (function scope, no marker): its harness clears the program cache itself.

pytest runs with --import-mode=importlib here, so this directory is put on sys.path for the suite's helper module
(aten_batch_norm_pm_support).
"""

import sys
from pathlib import Path

import pytest

TRACE_REGION_SIZE = 4 << 20  # bytes; one aten_batch_norm program per traced call needs far less

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


def pytest_collection_modifyitems(config, items):
    for item in items:
        path = Path(str(item.fspath)).resolve()
        if path.parent != _HERE or path.name.endswith("_host_perf.py"):
            continue
        item.add_marker(pytest.mark.use_module_device({"trace_region_size": TRACE_REGION_SIZE}))
