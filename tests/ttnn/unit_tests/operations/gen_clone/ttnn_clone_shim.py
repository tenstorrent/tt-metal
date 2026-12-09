# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""pytest plugin: run ttnn's own tests with ttnn.clone switched to gen_clone, counting calls and refusals.

    scripts/run_safe_pytest.sh --run-all -p tests.ttnn.unit_tests.operations.gen_clone.ttnn_clone_shim \
        tests/ttnn/unit_tests/operations/data_movement/test_clone.py

gen_clone has no native fallback, so every call is answered by gen_clone or raises. A refusal (the op's
SupportRefusal / ValueError / TypeError raised before any program is built) is counted, reported in the
terminal summary and re-raised, so the calling test fails. Zero refusals are allowed.
"""

import collections

import ttnn

_CALLS = 0
_REFUSALS = collections.Counter()


def pytest_configure(config):
    from ttnn.operations.gen_clone import gen_clone

    def clone_shim(*args, **kwargs):
        global _CALLS
        _CALLS += 1
        try:
            return gen_clone(*args, **kwargs)
        except (NotImplementedError, ValueError, TypeError) as exc:
            _REFUSALS[f"{type(exc).__name__}: {str(exc)[:200]}"] += 1
            raise

    config._gen_clone_native = ttnn.clone
    ttnn.clone = clone_shim


def pytest_unconfigure(config):
    native = getattr(config, "_gen_clone_native", None)
    if native is not None:
        ttnn.clone = native


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f"G6_CLONE_SHIM: calls={_CALLS} refusals={sum(_REFUSALS.values())}")
    for reason, count in _REFUSALS.most_common():
        terminalreporter.write_line(f"G6_CLONE_SHIM:   {count}x {reason}")
