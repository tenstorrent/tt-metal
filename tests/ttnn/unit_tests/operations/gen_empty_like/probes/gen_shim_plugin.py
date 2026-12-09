"""pytest plugin: route every ttnn.empty_like call to gen_empty_like (no fallback) and count.

Usage: PYTHONPATH=tests/ttnn/unit_tests/operations/gen_empty_like/probes \
  scripts/run_safe_pytest.sh -p gen_shim_plugin <ttnn tests that call ttnn.empty_like>
A refusal is any exception the op raises where the native op would not; the summary
prints ``G6_SHIM: calls=N refusals=M``.
"""

import ttnn
from ttnn.operations.gen_empty_like import gen_empty_like

_native = ttnn.empty_like
STATS = {"calls": 0, "refusals": 0}


def _shim(*args, **kwargs):
    STATS["calls"] += 1
    try:
        return gen_empty_like(*args, **kwargs)
    except Exception as e:
        try:
            _native(*args, **kwargs)
        except Exception:
            raise e  # the native op refuses too: not a refusal
        STATS["refusals"] += 1
        raise


ttnn.empty_like = _shim


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f"G6_SHIM: calls={STATS['calls']} refusals={STATS['refusals']}")
