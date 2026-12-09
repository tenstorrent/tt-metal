# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""pytest plugin: switch ttnn.interleaved_to_sharded to gen_interleaved_to_sharded while ttnn's own unit
tests run, and count how each call was answered. Not a test module (no test_ prefix).

    PYTHONPATH=tests/ttnn/unit_tests/operations/gen_interleaved_to_sharded \\
        scripts/run_safe_pytest.sh --run-all <ttnn test file> -p gen_i2s_ttnn_shim

Prints "G6_I2S_SHIM: calls=N answered=A ttnn_errors=E refusals=R" at session end. A refusal is a
call g6 refused with its own error (ValueError / support refusal / TypeError); ttnn_errors are the
calls rejected with ttnn's own error text (RuntimeError), which ttnn's tests expect. Zero refusals
is the bar.
"""

import pytest
import ttnn

from ttnn.operations.gen_interleaved_to_sharded import gen_interleaved_to_sharded

_STATS = {"calls": 0, "answered": 0, "ttnn_errors": 0, "refusals": 0}
_REFUSED = []


def _shim(*args, **kwargs):
    _STATS["calls"] += 1
    try:
        result = gen_interleaved_to_sharded(*args, **kwargs)
    except (ValueError, TypeError, NotImplementedError) as exc:
        _STATS["refusals"] += 1
        _REFUSED.append(f"{type(exc).__name__}: {exc}")
        raise
    except RuntimeError:
        _STATS["ttnn_errors"] += 1
        raise
    _STATS["answered"] += 1
    return result


def pytest_configure(config):
    ttnn.interleaved_to_sharded = _shim


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line("G6_I2S_SHIM: " + " ".join(f"{k}={v}" for k, v in _STATS.items()))
    for line in sorted(set(_REFUSED)):
        terminalreporter.write_line(f"G6_I2S_SHIM refusal: {line}")
