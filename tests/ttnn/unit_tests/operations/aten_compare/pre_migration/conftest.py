# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures for the aten_compare pre-migration suite.

Every test module in this directory runs on the root conftest's one-chip ``device``, opened once per module
(``use_module_device``) with a trace region, which the trace-replay test of the output-tensor spec needs. Tests that
count program-cache entries clear the cache themselves first (the module-scoped device shares it).
"""

from pathlib import Path

import pytest

TRACE_REGION_SIZE = 1 << 21
_HERE = Path(__file__).resolve().parent


def pytest_collection_modifyitems(items):
    # The module-scoped device fixture reads its params from the *module* node's marker, so mark each of this
    # directory's modules (its items inherit the marker). Items of other directories are left alone.
    marked = set()
    for item in items:
        module = item.getparent(pytest.Module)
        if module is None or module in marked:
            continue
        if Path(str(module.path)).resolve().parent != _HERE:
            continue
        module.add_marker(pytest.mark.use_module_device({"trace_region_size": TRACE_REGION_SIZE}))
        marked.add(module)
