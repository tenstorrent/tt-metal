"""Scratch: DSv4.1-Flash on the flat expert (main's default layout), device time and utilizations.
whole call: 8x4 stage (12 experts a chip), global tokens DS_CHUNKS (2048..16384), routings DS_ROUTINGS.
steady: DS_STEADY=1 -> stages 4x4 (24 experts) and 2x4 (48) at constant rows DS_ROWS; slope = per expert.
Run: PYTHONPATH=<this dir>:. scripts/run_safe_pytest.sh --run-all <this file> -q ; read the 'DS41' lines."""
import os
import pytest
from loguru import logger
import ttnn
from tests.ttnn.unit_tests.operations.experimental.moe_block.flat_routed_expert import (
    test_flat_routed_expert_checks as T,
)
from tt_py_test_utils_common.moe_block_op_checks import PERF_RUNS, median_us, op_device_times

T.cases.MODELS["mistral_large"] = dict(name="Mistral-Large (H6144 I6144)", H=6144, I=6144, E=128, K=4, act="silu")
MODEL = os.environ.get("DS_MODEL", "dsv41_flash")
CHUNKS = [int(c) for c in os.environ.get("DS_CHUNKS", "2048,4096,8192,16384").split(",")]
ROUTINGS = os.environ.get("DS_ROUTINGS", "uniform,zipf").split(",")
ROWS = [int(r) for r in os.environ.get("DS_ROWS", "32,64,128,256").split(",")]
STEADY = os.environ.get("DS_STEADY")
# variants: "name:pin=P,x_bf16,h_bf16,arena_bytes=N;..." (pin default 1)
VARIANTS = os.environ.get("DS_VARIANTS", "base:pin=1").split(";")
for r in ROWS:
    T.ROUTINGS[f"c{r}"] = (lambda r: lambda md, pc, chunk, seed: [r] * pc["epc"])(r)


_M = None


def _variant(v):
    name, _, kv = v.partition(":")
    pin, layout = 1, {}
    global _M
    _M = None
    for f in kv.split(","):
        k, _, val = f.partition("=")
        if not k:
            continue
        if k == "pin":
            pin = int(val)
        elif k == "m":
            _M = int(val)
        else:
            layout[k] = int(val) if val else True
    return name, pin, layout


def _setup(case, device, pin, layout):
    md = T.cases.MODELS[case.model]
    x, c_, r_, gids, spans = T._inputs(case)
    wsets = T.cases.weight_sets(md["H"], md["I"])
    op = T.weights_py.FlatRoutedExpert(
        device,
        [[wsets[e % T.cases.N_W] for e in range(len(gids))]],
        m=_M or case.chunk,
        H=md["H"],
        I=md["I"],
        gids=[gids],
        n_global=md["E"],
        act=md["act"],
        pin=pin,
        layout=layout or None,
    )
    args = (T._rm(x, ttnn.bfloat16, device), T._rm(c_, ttnn.uint32, device), T._rm(r_, ttnn.uint32, device))
    return op, args, spans


def _time(device, op, args):
    ttnn.deallocate(op(*args))

    def run():
        for _ in range(PERF_RUNS):
            ttnn.deallocate(op(*args))

    return median_us(op_device_times(device, run, T.FLAT_OPS)["flat_routed_expert"][-PERF_RUNS:])


@pytest.mark.timeout(3000)
@pytest.mark.parametrize("device_params", T.DEVICE_PARAMS, indirect=True)
def test_ds41(device):
    if STEADY:
        for stage in ("4x4", "2x4"):
            for rows in ROWS:
                case = T.FlatCase(MODEL, stage, 16384, f"c{rows}")
                op, args, _ = _setup(case, device, *_variant(VARIANTS[0])[1:])
                us = _time(device, op, args)
                op.close()
                logger.info(f"DS41 STEADY epc {T.cases.per_chip(MODEL, stage, 16384)['epc']} rows {rows}: {us:.1f} us")
        return
    for chunk in CHUNKS:
        for routing in ROUTINGS:
            for v in VARIANTS:
                name, pin, layout = _variant(v)
                case = T.FlatCase(MODEL, "8x4", chunk, routing)
                try:
                    op, args, spans = _setup(case, device, pin, layout)
                    us = _time(device, op, args)
                    op.close()
                except Exception as e:  # a variant the plan cannot fit
                    logger.info(f"DS41 WHOLE chunk {chunk} {routing} {name}: FAIL {str(e)[:120]!r}")
                    continue
                padded = sum(-(-c // 32) * 32 for _, c in spans)
                logger.info(f"DS41 WHOLE chunk {chunk} {routing} {name}: {us:.1f} us padded_rows {padded}")
