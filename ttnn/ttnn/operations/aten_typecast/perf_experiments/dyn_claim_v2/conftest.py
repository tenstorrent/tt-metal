# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden-suite plumbing for test_dcv2_golden.py: the golden dir's conftest (module device, `numerics` marker)."""

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "numerics: numerical-stability / data-distribution regression tests")


def pytest_collection_modifyitems(items):
    for item in items:
        item.add_marker(pytest.mark.use_module_device)
