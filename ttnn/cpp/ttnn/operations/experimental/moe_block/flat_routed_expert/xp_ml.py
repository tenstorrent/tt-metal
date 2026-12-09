"""Scratch: one Mistral-Large flat call per process (4x4 stage, 8 experts a chip, XP_ROWS rows each, pin 0) with
probe_acct.hpp's wait accounting in the gate/up compute kernel; parse the profiler csv with xbf16_parse.py."""
import os
import pytest
import ttnn
from tests.ttnn.unit_tests.operations.experimental.moe_block.flat_routed_expert import (
    test_flat_routed_expert_checks as T,
)

T.cases.MODELS["mistral_large"] = dict(name="Mistral-Large", H=6144, I=6144, E=128, K=4, act="silu")
ROWS = int(os.environ["XP_ROWS"])
T.ROUTINGS["xp"] = lambda md, pc, chunk, seed: [ROWS] * pc["epc"]


@pytest.mark.parametrize("device_params", T.DEVICE_PARAMS, indirect=True)
def test_xp(device):
    md, pc = T.cases.MODELS["mistral_large"], T.cases.per_chip("mistral_large", "4x4", 16384)
    epc = pc["epc"]
    gids = [(md["E"] // epc) * e + 1 for e in range(epc)]
    op = T.weights_py.FlatRoutedExpert(
        device, "uninitialized", m=16384, H=md["H"], I=md["I"], gids=[gids], n_global=md["E"], act=md["act"], pin=0
    )
    x, c_, r_, _, _ = T._inputs(T.FlatCase("mistral_large", "4x4", 16384, "xp"))
    args = (T._rm(x, ttnn.bfloat16, device), T._rm(c_, ttnn.uint32, device), T._rm(r_, ttnn.uint32, device))
    for _ in range(3):
        ttnn.deallocate(op(*args))
        ttnn.synchronize_device(device)
        ttnn.ReadDeviceProfiler(device)
