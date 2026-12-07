# Pytest plugin (Refinement 3): swaps ttnn.tilize_with_zero_padding for the op and counts refusals.
# Use: PYTHONPATH=tests/ttnn/unit_tests/operations/g6_tilize_with_zero_padding/probes scripts/run_safe_pytest.sh -p g6shim <ttnn tests>
import ttnn, pytest
from ttnn.operations.g6_tilize_with_zero_padding import g6_tilize_with_zero_padding as G

STATS = {"calls": 0, "refused": 0}


def shim(*args, **kwargs):
    STATS["calls"] += 1
    try:
        return G(*args, **kwargs)
    except (TypeError, NotImplementedError, ValueError) as e:
        STATS["refused"] += 1
        print("SHIM_REFUSED", repr(e)[:200])
        raise


ttnn.tilize_with_zero_padding = shim


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(f"SHIM_STATS calls={STATS['calls']} refused={STATS['refused']}")
