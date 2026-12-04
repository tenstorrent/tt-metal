# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""pytest plugin (Refinement 6): ttnn.zeros_like -> g6_zeros_like for ttnn's own unit tests.

Usage: PYTHONPATH=tests/ttnn/unit_tests/operations/g6_zeros_like/shim scripts/run_safe_pytest.sh \
           -p g6_zeros_like_shim <ttnn test files>
Every call is answered by g6_zeros_like (no fallback); a refusal raises and is counted. The session summary
prints the number of calls and refusals (zero allowed).
"""

import collections

import ttnn

from ttnn.operations.g6_zeros_like import g6_zeros_like

CALLS = 0
REFUSALS = collections.Counter()


def _shim(*args, **kwargs):
    global CALLS
    CALLS += 1
    try:
        return g6_zeros_like(*args, **kwargs)
    except Exception as exc:
        REFUSALS[f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"] += 1
        raise


ttnn.zeros_like = _shim


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f"G6_ZEROS_LIKE_SHIM: calls={CALLS} refusals={sum(REFUSALS.values())}")
    for reason, n in REFUSALS.most_common():
        terminalreporter.write_line(f"G6_ZEROS_LIKE_SHIM:   {n}x {reason}")
