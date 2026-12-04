# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""pytest plugin (-p): rebinds ttnn.zeros to g6_zeros while ttnn's own unit tests run, and counts refusals.

A refusal is a call g6_zeros raised on while native ttnn.zeros answers it; the shim then returns native's result so
the test keeps running, and the summary lists every refusal. A call both reject is the test's own expected error.
Usage: scripts/run_safe_pytest.sh --run-all <ttnn test> -p g6_zeros_shim_plugin  (with PYTHONPATH=tests/ttnn/unit_tests/operations/g6_zeros/shim)
"""
import ttnn

from ttnn.operations.g6_zeros import g6_zeros

_native = ttnn.zeros
CALLS = 0
REFUSALS = []


def _shim(*args, **kwargs):
    global CALLS
    CALLS += 1
    try:
        return g6_zeros(*args, **kwargs)
    except Exception as ours:
        result = _native(*args, **kwargs)  # raises too -> an invalid call, not a refusal
        REFUSALS.append(f"{type(ours).__name__}: {str(ours)[:160]}")
        return result


def pytest_configure(config):
    ttnn.zeros = _shim


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f"G6_ZEROS_SHIM: calls={CALLS} refusals={len(REFUSALS)}")
    for r in REFUSALS:
        terminalreporter.write_line(f"G6_ZEROS_SHIM refusal: {r}")
