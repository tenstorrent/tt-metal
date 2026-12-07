# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""pytest plugin: switch ttnn.squeeze to g6_squeeze for ttnn's own unit tests, count refusals.

Run: PYTHONPATH=$PWD:tests/ttnn/unit_tests/operations/g6_squeeze scripts/run_safe_pytest.sh --run-all \
       tests/ttnn/unit_tests/base_functionality/test_squeeze.py -p g6_squeeze_shim_plugin
A refusal = the op raises on a call stock answers; it is re-raised (the test fails) and counted.
"""
import ttnn

from ttnn.operations.g6_squeeze import g6_squeeze

_stock = ttnn.squeeze
STATS = {"calls": 0, "refusals": 0, "errors_like_stock": 0}


def _shim(*args, **kwargs):
    STATS["calls"] += 1
    try:
        return g6_squeeze(*args, **kwargs)
    except Exception as op_exc:
        try:
            _stock(*args, **kwargs)
        except Exception as stock_exc:
            if isinstance(op_exc, type(stock_exc)):
                STATS["errors_like_stock"] += 1
                raise
        STATS["refusals"] += 1
        raise


def pytest_configure(config):
    ttnn.squeeze = _shim


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f"G6_SQUEEZE_SHIM: {STATS}")
