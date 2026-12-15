# CMD_STREAM comparison: flat expert device time by the device profiler (QuietBox: no real-time profiler records).
# Per case: one warm call, then 5 calls, then ReadDeviceProfiler; the case order goes to $CMP_MARK so the ops CSV
# (6 FlatRoutedExpert rows a case, then 1 a case for accuracy) can be split. Cases: $CMP_CASES (comma-separated ids).
import os

import pytest
import ttnn

from tests.ttnn.unit_tests.operations.experimental.moe_block.flat_routed_expert.test_flat_routed_expert_checks import (
    CASES,
    DEVICE_PARAMS,
    _check_accuracy,
    _params,
    _setup,
    _skip_unless_supported,
)

_ids = [s for s in os.environ.get("CMP_CASES", "").split(",") if s]
SEL = [c for c in CASES if c.id in _ids] if _ids else [c for c in CASES if c.routing == "uniform"]
ACC = [c for c in SEL if c.id in os.environ.get("CMP_ACC", "").split(",")]
MARK = os.environ.get("CMP_MARK", "/tmp/cmp_mark.txt")


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("case", _params(SEL))
def test_cmp_perf(device, case):
    _skip_unless_supported(device)
    op, args, _, _ = _setup(case, device)
    ttnn.deallocate(op(*args))
    ttnn.synchronize_device(device)
    for _ in range(5):
        ttnn.deallocate(op(*args))
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    op.close()
    with open(MARK, "a") as f:
        f.write(f"perf {case.id}\n")


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("case", _params(ACC))
def test_cmp_acc(device, case):
    _skip_unless_supported(device)
    _check_accuracy(case, device)
    ttnn.ReadDeviceProfiler(device)
    with open(MARK, "a") as f:
        f.write(f"acc {case.id}\n")
