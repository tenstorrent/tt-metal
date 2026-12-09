# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_unary pre-migration suite.

Every test in this directory uses the root conftest's one-chip ``device`` fixture, made module-scoped here and opened
with a trace region (the replay test of ``test_aten_unary_output_tensor.py`` captures a trace). Tests that count
program-cache entries clear the cache themselves first, so the shared device leaves them no stale state.
"""

from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent

# One unary call's trace is a few kB of dispatch commands; 1 MiB leaves room for every call of inputs().
TRACE_REGION_SIZE = 1 << 20


def pytest_collection_modifyitems(config, items):
    for item in items:
        if Path(str(item.path)).resolve().parent != _HERE:
            continue
        if item.get_closest_marker("use_module_device") is None:
            item.add_marker(pytest.mark.use_module_device({"trace_region_size": TRACE_REGION_SIZE}))
