# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pytest plugin: route every ttnn.move call of a test session to gen_move and count refusals.

    scripts/run_safe_pytest.sh -p tests.ttnn.unit_tests.operations.gen_move.shim.gen_move_shim_plugin \
        tests/ttnn/unit_tests/operations/reduce/test_intimg.py
"""

import ttnn

from ttnn.operations.gen_move import gen_move

STATS = {"calls": 0, "refusals": []}


def _shim(*args, **kwargs):
    STATS["calls"] += 1
    try:
        return gen_move(*args, **kwargs)
    except Exception as e:  # noqa: BLE001
        STATS["refusals"].append(f"{type(e).__name__}: {str(e)[:200]}")
        raise


def pytest_configure(config):
    ttnn.move = _shim


def pytest_sessionfinish(session, exitstatus):
    print(f"\nG6_MOVE_SHIM: calls={STATS['calls']} refusals={len(STATS['refusals'])}")
    for r in STATS["refusals"]:
        print(f"G6_MOVE_SHIM refusal: {r}")
