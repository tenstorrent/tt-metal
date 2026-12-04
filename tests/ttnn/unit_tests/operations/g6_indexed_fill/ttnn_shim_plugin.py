# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""pytest plugin: route ttnn.indexed_fill to g6_indexed_fill while ttnn's own tests run.

    scripts/run_safe_pytest.sh --run-all -p tests.ttnn.unit_tests.operations.g6_indexed_fill.ttnn_shim_plugin \
        tests/ttnn/unit_tests/operations/data_movement/test_indexed_fill.py

Every call is answered by g6_indexed_fill (there is no fallback to run); the summary prints the
number of calls and of calls that raised (a raise is only correct where ttnn raises too).
"""

import ttnn

from ttnn.operations.g6_indexed_fill import g6_indexed_fill

CALLS = {"answered": 0, "raised": 0}


def _shim(*args, **kwargs):
    try:
        out = g6_indexed_fill(*args, **kwargs)
    except Exception:
        CALLS["raised"] += 1
        raise
    CALLS["answered"] += 1
    return out


def pytest_configure(config):
    ttnn.indexed_fill = _shim


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(
        f"G6_SHIM: g6_indexed_fill answered {CALLS['answered']} calls, raised on {CALLS['raised']}"
    )
