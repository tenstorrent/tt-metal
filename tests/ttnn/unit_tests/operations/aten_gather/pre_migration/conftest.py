# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the aten_gather pre-migration suite.

aten_gather runs on one chip: every test here uses the root conftest's one-chip ``device`` fixture, opened once per
module (``use_module_device``) with a trace region, which ``test_aten_gather_output_tensor.py``'s replay test needs.
Tests that count program-cache entries clear the cache first, so the shared module device does not leak state into
their counts.
"""

from pathlib import Path

import pytest

TRACE_REGION_BYTES = 4 * 1024 * 1024  # a few traced calls of one program each
_HERE = Path(__file__).resolve().parent


def pytest_collection_modifyitems(config, items):
    for item in items:
        if Path(str(item.fspath)).resolve().parent == _HERE:
            item.add_marker(pytest.mark.use_module_device({"trace_region_size": TRACE_REGION_BYTES}))
