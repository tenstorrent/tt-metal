# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""pytest plugin: switch gen_empty in for ttnn.empty (Refinement 2 check).

Usage (from the tt-metal root):
    PYTHONPATH=tests/ttnn/unit_tests/operations/gen_empty \\
        scripts/run_safe_pytest.sh -p ttnn_empty_shim <ttnn tests that call ttnn.empty>

Every ttnn.empty call is answered by gen_empty only (no fallback to the native
op). A refusal is a SupportRefusal or a TypeError (a call form the op's
signature does not take) where ttnn.empty would have answered; the shim
counts calls and refusals, prints them at the end of the session, and fails
the session if any call was refused.
"""

import pytest

import ttnn
from ttnn.operations._op_contract import SupportRefusal
from ttnn.operations.gen_empty import gen_empty

_STATS = {"calls": 0, "refusals": []}
_NATIVE = None


def _shim(*args, **kwargs):
    _STATS["calls"] += 1
    try:
        return gen_empty(*args, **kwargs)
    except (SupportRefusal, TypeError) as exc:
        # A refusal only if the native op would have answered this call.
        try:
            out = _NATIVE(*args, **kwargs)
        except Exception:  # noqa: BLE001 — the native op rejects it too: not a refusal
            raise exc
        ttnn.deallocate(out)
        _STATS["refusals"].append(f"{type(exc).__name__}: {exc}")
        raise


def pytest_configure(config):
    global _NATIVE
    _NATIVE = ttnn.empty
    ttnn.empty = _shim


def pytest_unconfigure(config):
    if _NATIVE is not None:
        ttnn.empty = _NATIVE


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    terminalreporter.write_line(
        f"G6_EMPTY_SHIM: ttnn.empty calls answered by gen_empty: {_STATS['calls']}, refusals: {len(_STATS['refusals'])}"
    )
    for r in _STATS["refusals"][:20]:
        terminalreporter.write_line(f"G6_EMPTY_SHIM refusal: {r}")


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    if _STATS["refusals"]:
        session.exitstatus = 1
