"""Preload check + timing on one chip (copy under tests/.../flat_routed_expert/ to run; imports the checks test).
For each case: y of a normal launch vs y of a launch that starts with the first PRE loads preloaded (must be bit-identical
on every active row), then the device time of the preloaded launch vs a normal one (the preload launch is timed apart:
in the MoE block it runs during dispatch). Env PRE_LOADS (default 2), PRE_CASES (comma list of case ids)."""
import os
import pytest
import torch
from loguru import logger
import ttnn
from tests.ttnn.unit_tests.operations.experimental.moe_block.flat_routed_expert import (
    test_flat_routed_expert_checks as T,
)
from op_checks import PERF_RUNS, median_us, op_device_times

PRE = int(os.environ.get("PRE_LOADS", "2"))
IDS = os.environ.get(
    "PRE_CASES",
    "glm53-4x4-10240-uniform,glm53-4x4-5120-uniform,glm53-8x4-5120-uniform,glm53-8x4-5120-hot,"
    "glm53-8x4-10240-zipf,k3-4x4-2560-uniform,dsv41_flash-8x4-5120-hot,m3-8x4-5120-uniform",
).split(",")
CASES = [c for c in T.CASES if c.id in IDS]


@pytest.mark.timeout(1800)
@pytest.mark.parametrize("device_params", T.DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_preload(device, case):
    op, args, (x, spans), _ = T._setup(case, device)
    y0 = ttnn.to_torch(op(*args)).float()
    op.preload(*args, loads=PRE)
    y1 = ttnn.to_torch(op(*args, preloaded=PRE)).float()
    bad = [e for e, (o, c) in enumerate(spans) if c and not torch.equal(y0[o : o + c], y1[o : o + c])]
    assert not bad, f"{case.id}: experts {bad} differ between a normal and a preloaded launch"
    # a second preloaded launch needs its own preload (the rings were consumed): repeat to be sure it is stable
    op.preload(*args, loads=PRE)
    y2 = ttnn.to_torch(op(*args, preloaded=PRE)).float()
    assert all(
        torch.equal(y0[o : o + c], y2[o : o + c]) for o, c in spans if c
    ), f"{case.id}: second preloaded launch differs"

    def normal():
        for _ in range(PERF_RUNS):
            ttnn.deallocate(op(*args))

    def preloaded():
        for _ in range(PERF_RUNS):
            op.preload(*args, loads=PRE)
            ttnn.deallocate(op(*args, preloaded=PRE))

    op.close()  # (frees the persistent arena: a normal launch allocates its own, and both do not fit L1)
    tn = op_device_times(device, normal, T.FLAT_OPS)["flat_routed_expert"][-PERF_RUNS:]
    tp = op_device_times(device, preloaded, T.FLAT_OPS)["flat_routed_expert"][-2 * PERF_RUNS :]
    pre_t, main_t = tp[0::2], tp[1::2]
    logger.info(
        f"PRELOAD {case.id} loads {PRE}: normal {median_us(tn):.1f} us | preloaded launch {median_us(main_t):.1f} us "
        f"({100 * (median_us(main_t) / median_us(tn) - 1):+.1f}%) | preload launch {median_us(pre_t):.1f} us"
    )
    op.close()
