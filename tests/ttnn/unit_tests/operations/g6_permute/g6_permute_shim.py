# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""pytest plugin: ttnn.permute -> g6_permute for the whole session, counting refusals (Refinement 7).

    scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/data_movement/test_permute.py \
        -p tests.ttnn.unit_tests.operations.g6_permute.g6_permute_shim

A refusal is a call g6_permute rejects with its contract errors (UnsupportedAxisValue, ExcludedCell,
NotImplementedError); errors ttnn itself raises for the same call (malformed dims) are answers. The
session summary prints the count; any refusal fails the session.
"""

import functools

import pytest
import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

CALLS = 0
REFUSALS = []
_native = ttnn.permute


def _shim(*args, **kwargs):
    global CALLS
    from ttnn.operations.g6_permute import g6_permute

    CALLS += 1
    try:
        return g6_permute(*args, **kwargs)
    except (UnsupportedAxisValue, ExcludedCell, NotImplementedError) as exc:
        REFUSALS.append(repr(exc)[:300])
        raise


_shim = functools.wraps(_native)(_shim)


def pytest_configure(config):
    ttnn.permute = _shim


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    terminalreporter.write_line(f"G6_PERMUTE_SHIM: {CALLS} calls, {len(REFUSALS)} refusals")
    for reason in sorted(set(REFUSALS)):
        terminalreporter.write_line(f"G6_PERMUTE_SHIM refusal: {REFUSALS.count(reason)}x {reason}")


def pytest_sessionfinish(session, exitstatus):
    if REFUSALS and session.exitstatus == 0:
        session.exitstatus = 1
