"""Scratch (not in the suite): the flat expert in steady state - many experts a chip with the same rows each, so the
weight stream, not the ramp-up, sets the time. Per experts-a-chip (8 / 16 / 32 / 64 = GLM-5.3 on 8x4 / 4x4 / 2x4 / 1x4
chips) it builds the op once and times it at several constant rows per expert.
Run: scripts/run_safe_pytest.sh --run-all <this file> -q ; read the 'STEADY' log lines (env STEADY_ROWS=32,64,128,256)."""
import os
import pytest
from loguru import logger
import ttnn
from tests.ttnn.unit_tests.operations.experimental.moe_block.flat_routed_expert import (
    test_flat_routed_expert_checks as T,
)
from op_checks import PERF_RUNS, median_us, op_device_times

T.cases.STAGES["1x4"] = (1, 4)
ROWS = [int(r) for r in os.environ.get("STEADY_ROWS", "32,64,128,256").split(",")]
for r in ROWS:
    T.ROUTINGS[f"c{r}"] = (lambda r: lambda md, pc, chunk, seed: [r] * pc["epc"])(r)
MODEL = os.environ.get("STEADY_MODEL", "glm53")
STAGES = os.environ.get("STEADY_STAGES", "8x4,4x4,2x4,1x4").split(",")


@pytest.mark.timeout(3000)
@pytest.mark.parametrize("device_params", T.DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("stage", STAGES)
def test_steady(device, stage):
    md = T.cases.MODELS[MODEL]
    pc = T.cases.per_chip(MODEL, stage, 10240)
    epc = pc["epc"]
    wsets = T.cases.weight_sets(md["H"], md["I"])
    gids = [(md["E"] // epc) * e + 1 for e in range(epc)]
    op = T.weights_py.FlatRoutedExpert(
        device,
        [[wsets[e % T.cases.N_W] for e in range(epc)]],
        m=10240,
        H=md["H"],
        I=md["I"],
        gids=[gids],
        n_global=md["E"],
        act=md["act"],
        pin=1,
    )
    for rows in ROWS:
        case = T.FlatCase(MODEL, stage, 10240, f"c{rows}")
        x, c_, r_, _, _ = T._inputs(case)
        args = (T._rm(x, ttnn.bfloat16, device), T._rm(c_, ttnn.uint32, device), T._rm(r_, ttnn.uint32, device))
        ttnn.deallocate(op(*args))

        def run():
            for _ in range(PERF_RUNS):
                ttnn.deallocate(op(*args))

        t = op_device_times(device, run, T.FLAT_OPS)["flat_routed_expert"][-PERF_RUNS:]
        logger.info(f"STEADY {MODEL} epc {epc} rows {rows}: {median_us(t):.1f} us")
    op.close()
