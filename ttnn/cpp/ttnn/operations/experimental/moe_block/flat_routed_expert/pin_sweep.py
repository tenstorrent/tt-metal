"""Pinning-parameter sweep on one chip (copy under tests/.../flat_routed_expert/ to run; imports the checks test).
For each model stage: weights "uninitialized" (timing only), zipf routings (exponents x seeds, same token total as uniform)
and uniform; for each config 'ratio:chunk:cold' (pin_min_ratio / pin chunk sub-blocks / cold expert sub-blocks; 8:1:2 is the
default) the op device time. Needs the FLAT_PIN_RATIO / FLAT_PIN_COLD host override (x_pin_params_override.patch).
Env: PIN_CONFIGS="8:1:2,4:1:2,...", PIN_STAGES="glm53:4x4:10240,k3:8x4:5120", PIN_ZIPF="0.8,1.0,1.2,1.5", PIN_SEEDS="1,2".
Output: log lines 'PINSW <model> <stage> <chunk> <routing> <config>: <us>'."""
import os
import pytest
import torch
from loguru import logger
import ttnn
from tests.ttnn.unit_tests.operations.experimental.moe_block.flat_routed_expert import (
    test_flat_routed_expert_checks as T,
)
from op_checks import PERF_RUNS, median_us, op_device_times

CONFIGS = [
    tuple(int(v) for v in c.split(":")) for c in os.environ.get("PIN_CONFIGS", "8:1:2,4:1:2,3:1:2,2:1:2").split(",")
]
STAGES = [
    tuple(s.split(":"))
    for s in os.environ.get(
        "PIN_STAGES",
        "glm53:4x4:10240,glm53:8x4:10240,glm53:8x4:5120,glm53_flash:4x4:10240,k3:4x4:2560,k3:8x4:5120,k27:4x4:5120",
    ).split(",")
]
ZIPF = [float(v) for v in os.environ.get("PIN_ZIPF", "0.8,1.0,1.2,1.5").split(",")]
SEEDS = [int(v) for v in os.environ.get("PIN_SEEDS", "1,2").split(",")]


def zipf_counts(md, pc, chunk, seed, s):
    total, E = sum(T.cases.uniform_counts(md["E"], md["K"], pc["epc"], chunk, seed)), pc["epc"]
    g = torch.Generator().manual_seed(seed)
    w = 1.0 / torch.arange(1, E + 1, dtype=torch.float64) ** s
    w = w[torch.randperm(E, generator=g)]
    return [min(chunk, int(v)) for v in (w / w.sum() * total).round()]


def clear_cache(device):
    for name in ("disable_and_clear_program_cache", "clear_program_cache"):
        if hasattr(device, name):
            getattr(device, name)()
            if name.startswith("disable"):
                device.enable_program_cache()
            return


@pytest.mark.timeout(3000)
@pytest.mark.parametrize("device_params", T.DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("model,stage,chunk", STAGES, ids=lambda v: str(v))
def test_pin_sweep(device, model, stage, chunk):
    chunk = int(chunk)
    md, pc = T.cases.MODELS[model], T.cases.per_chip(model, stage, chunk)
    epc = pc["epc"]
    gids = [(md["E"] // epc) * e + 1 for e in range(epc)]
    op = T.weights_py.FlatRoutedExpert(
        device, "uninitialized", m=chunk, H=md["H"], I=md["I"], gids=[gids], n_global=md["E"], act=md["act"], pin=1
    )
    routings = [("uniform", 0, None)] + [(f"zipf{s}", seed, s) for s in ZIPF for seed in SEEDS]
    inputs = {}
    for name, seed, s in routings:
        T.ROUTINGS["__sw"] = (
            lambda s, seed: lambda md_, pc_, ch, sd: zipf_counts(md_, pc_, ch, seed, s)
            if s
            else T.cases.uniform_counts(md_["E"], md_["K"], pc_["epc"], ch, 1)
        )(s, seed)
        x, c_, r_, _, _ = T._inputs(T.FlatCase(model, stage, chunk, "__sw"))
        inputs[(name, seed)] = (
            T._rm(x, ttnn.bfloat16, device),
            T._rm(c_, ttnn.uint32, device),
            T._rm(r_, ttnn.uint32, device),
        )
    for ratio, pin, cold in CONFIGS:
        os.environ["FLAT_PIN_RATIO"], os.environ["FLAT_PIN_COLD"] = str(ratio), str(cold)
        op.pin = pin
        clear_cache(device)
        for name, seed, s in routings:
            args = inputs[(name, seed)]
            ttnn.deallocate(op(*args))

            def run():
                for _ in range(PERF_RUNS):
                    ttnn.deallocate(op(*args))

            t = op_device_times(device, run, T.FLAT_OPS)["flat_routed_expert"][-PERF_RUNS:]
            logger.info(f"PINSW {model} {stage} {chunk} {name}/{seed} {ratio}:{pin}:{cold}: {median_us(t):.1f}")
    op.close()
