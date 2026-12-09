# Pytest plugin: route ttnn.reshard to gen_reshard for ttnn's own tests and count calls.
# Usage: run_safe_pytest.sh <test> -p tests.ttnn.unit_tests.operations.gen_reshard.probes.reshard_shim_plugin
import ttnn
from ttnn.operations.gen_reshard import gen_reshard

CALLS = {"answered": 0, "refused": 0}
_native = ttnn.reshard


def _shim(*args, **kwargs):
    try:
        out = gen_reshard(*args, **kwargs)
    except Exception:
        CALLS["refused"] += 1
        raise
    CALLS["answered"] += 1
    return out


def pytest_configure(config):
    ttnn.reshard = _shim


def pytest_unconfigure(config):
    ttnn.reshard = _native
    print(f"\nG6_RESHARD_SHIM: answered={CALLS['answered']} refused={CALLS['refused']}")
