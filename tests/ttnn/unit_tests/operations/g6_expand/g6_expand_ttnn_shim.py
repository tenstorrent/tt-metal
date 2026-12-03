# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""pytest plugin: ttnn.expand -> g6_expand for a whole session; counts calls and refusals.

    PYTHONPATH=tests/ttnn/unit_tests/operations/g6_expand scripts/run_safe_pytest.sh --run-all \\
        tests/ttnn/unit_tests/base_functionality/test_expand.py -p g6_expand_ttnn_shim
"""

import ttnn

STATS = {"calls": 0, "refusals": 0, "reasons": {}}


def pytest_configure(config):
    from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
    from ttnn.operations.g6_expand import g6_expand

    def shim(*args, **kwargs):
        STATS["calls"] += 1
        try:
            return g6_expand(*args, **kwargs)
        except (ExcludedCell, UnsupportedAxisValue) as exc:
            STATS["refusals"] += 1
            STATS["reasons"][str(exc)] = STATS["reasons"].get(str(exc), 0) + 1
            raise

    ttnn.expand = shim


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    terminalreporter.write_line(
        f"G6_EXPAND_SHIM: calls={STATS['calls']} refusals={STATS['refusals']} reasons={STATS['reasons']}"
    )
