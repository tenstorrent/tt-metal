# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""pytest plugin: route ttnn.repeat to gen_repeat for a run of ttnn's own tests, and count the calls.

    pytest -p tests.ttnn.unit_tests.operations.gen_repeat.gen_repeat_shim_plugin <ttnn test files>

Every ttnn.repeat call is answered by gen_repeat (there is no fallback to the native op). A call
gen_repeat refuses (a "gen_repeat:" ValueError / RuntimeError) is counted as a refusal and re-raised,
so the test fails. The session summary prints the call and refusal counts.
"""

import functools

import ttnn

from ttnn.operations.gen_repeat import gen_repeat

_native_repeat = ttnn.repeat
CALLS = 0
REFUSALS = []


@functools.wraps(_native_repeat)
def _shim(*args, **kwargs):
    global CALLS
    CALLS += 1
    try:
        return gen_repeat(*args, **kwargs)
    except (ValueError, RuntimeError) as exc:
        if str(exc).startswith("gen_repeat"):
            REFUSALS.append(str(exc))
        raise


def pytest_configure(config):
    ttnn.repeat = _shim


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(
        f"G6_REPEAT_SHIM: {CALLS} ttnn.repeat calls answered by gen_repeat, {len(REFUSALS)} refused"
    )
    for reason in sorted(set(REFUSALS)):
        terminalreporter.write_line(f"G6_REPEAT_SHIM: refusal {REFUSALS.count(reason)}x {reason}")
