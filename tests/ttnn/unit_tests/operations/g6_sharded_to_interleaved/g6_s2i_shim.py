# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Pytest plugin: run ttnn's own tests with ``ttnn.sharded_to_interleaved`` switched to
``g6_sharded_to_interleaved`` (Refinement 4 acceptance).

Every call is answered by g6_sharded_to_interleaved; a refusal (any exception it raises) is
counted and re-raised, so the test that made the call fails. The session summary prints the call
and refusal counts; zero refusals are allowed.

    scripts/run_safe_pytest.sh --run-all -p tests.ttnn.unit_tests.operations.g6_sharded_to_interleaved.g6_s2i_shim \\
        tests/ttnn/unit_tests/operations/data_movement/test_sharded_to_interleaved_oob.py
"""

import collections

import ttnn

CALLS = 0
REFUSALS = collections.Counter()
_NATIVE = None


def _shim(*args, **kwargs):
    global CALLS
    from ttnn.operations.g6_sharded_to_interleaved import g6_sharded_to_interleaved

    CALLS += 1
    try:
        return g6_sharded_to_interleaved(*args, **kwargs)
    except Exception as exc:
        REFUSALS[f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"] += 1
        raise


def pytest_configure(config):
    global _NATIVE
    _NATIVE = ttnn.sharded_to_interleaved
    ttnn.sharded_to_interleaved = _shim


def pytest_unconfigure(config):
    if _NATIVE is not None:
        ttnn.sharded_to_interleaved = _NATIVE


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f"G6_S2I_SHIM: calls={CALLS} refusals={sum(REFUSALS.values())}", bold=True)
    for reason, count in REFUSALS.most_common():
        terminalreporter.write_line(f"G6_S2I_SHIM:   {count}x {reason}")
