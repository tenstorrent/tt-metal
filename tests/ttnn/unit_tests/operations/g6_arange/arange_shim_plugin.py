# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""pytest plugin: route every ttnn.arange call to g6_arange, no fallback (Refinement 2 check).

    scripts/run_safe_pytest.sh <ttnn test> -p tests.ttnn.unit_tests.operations.g6_arange.arange_shim_plugin

A call g6_arange refuses where stock answers is counted as a refusal; the session summary prints the
count (zero allowed). Stock is called only to tell refusal from a shared error.
"""
import ttnn

from ttnn.operations.g6_arange import g6_arange

_stock = ttnn.arange
_counts = {"calls": 0, "refusals": 0}


def _shim(*args, **kwargs):
    _counts["calls"] += 1
    try:
        return g6_arange(*args, **kwargs)
    except Exception:
        try:
            _stock(*args, **kwargs)
        except Exception:
            raise  # stock refuses too: same behavior
        _counts["refusals"] += 1
        raise


def pytest_configure(config):
    ttnn.arange = _shim


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f"G6_ARANGE_SHIM: calls={_counts['calls']} refusals={_counts['refusals']}")
