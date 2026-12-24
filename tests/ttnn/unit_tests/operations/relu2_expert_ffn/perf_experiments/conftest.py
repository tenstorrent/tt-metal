# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf-tournament micro-benchmarks (isolated experiments, not op tests): skipped unless RELU2_PERF_EXPERIMENTS=1."""

import os

import pytest


def pytest_collection_modifyitems(config, items):
    for item in items:
        item.add_marker(pytest.mark.use_module_device)
        if os.environ.get("RELU2_PERF_EXPERIMENTS") != "1":
            item.add_marker(pytest.mark.skip(reason="perf experiment; set RELU2_PERF_EXPERIMENTS=1"))
