# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""pytest plugin: route every ttnn.split call to g6_split and count them (Refinement 2).

usage: PYTHONPATH=tests/ttnn/unit_tests/operations/g6_split:$PYTHONPATH scripts/run_safe_pytest.sh <test> -p ttnn_split_shim
"""

import ttnn
from ttnn.operations.g6_split import g6_split

_stock = ttnn.split
CALLS = {"op": 0}


def _shim(*a, **k):
    CALLS["op"] += 1
    return g6_split(*a, **k)


ttnn.split = _shim


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f"G6SHIM: g6_split answered {CALLS['op']} ttnn.split calls, 0 forwarded to stock")
