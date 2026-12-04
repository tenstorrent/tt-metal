# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""pytest plugin: switch ttnn.pad to g6_pad for a run of ttnn's own tests and count refusals.

    scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/data_movement/test_pad.py \
        -p tests.ttnn.unit_tests.operations.g6_pad.g6_pad_shim

Every ttnn.pad call goes to g6_pad. When g6_pad raises, the same call is tried on the native op: if that answers,
the call is a REFUSAL (g6_pad took fewer calls than ttnn.pad; the test fails with g6_pad's error); if it raises
too, the error is ttnn.pad's own (an expected error, e.g. front padding in TILE layout). The summary lists the
counts and every refusal reason; zero refusals is the Refinement 4 bar.
"""

import collections
import functools

import ttnn

_STATS = {"calls": 0, "answered": 0, "expected_errors": 0, "refused": 0}
_REASONS = collections.Counter()
_native = None


def _shim(*args, **kwargs):
    from ttnn.operations.g6_pad import g6_pad

    _STATS["calls"] += 1
    try:
        out = g6_pad(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        try:
            _native(*args, **kwargs)
        except Exception:  # noqa: BLE001
            _STATS["expected_errors"] += 1
            raise exc
        _STATS["refused"] += 1
        _REASONS[f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"] += 1
        raise
    _STATS["answered"] += 1
    return out


def pytest_configure(config):
    global _native
    if _native is None:
        _native = ttnn.pad
        shim = functools.wraps(_native)(_shim) if hasattr(_native, "__name__") else _shim
        shim.__doc__ = getattr(_native, "__doc__", None)
        ttnn.pad = shim


def pytest_terminal_summary(terminalreporter):
    tr = terminalreporter
    tr.write_line(
        "G6_PAD_SHIM: calls={calls} answered={answered} expected_errors={expected_errors} refused={refused}".format(
            **_STATS
        )
    )
    for reason, n in _REASONS.most_common():
        tr.write_line(f"G6_PAD_SHIM refusal {n}x  {reason}")
