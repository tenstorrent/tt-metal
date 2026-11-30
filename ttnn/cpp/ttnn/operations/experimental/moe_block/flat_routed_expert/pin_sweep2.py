"""Pinning sweep over many routing distributions on one chip (copy under tests/.../flat_routed_expert/ to run).
Per model stage: weights "uninitialized", zero-filled x (timing only), routings from several families with the SAME token
total as the uniform routing (zipf, lognormal, dirichlet, hotk = k hot experts taking a share, sparse = empty experts,
bimodal) x seeds, and uniform; per config 'ratio:chunk:cold[:hot]' (hot = pin_hot_experts, default 1) the op device time, switched through the op's layout
(FlatLayoutOptions pin_min_ratio / pin_cold_sub_blocks; pin = chunk). Output: 'PINSW2 model stage chunk dist/seed cfg: us'.
Env: PIN_CONFIGS, PIN_STAGES (model:stage:chunk,...), PIN_SEEDS."""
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
    tuple(int(v) for v in c.split(":")) + (1,) * (4 - len(c.split(":")))
    for c in os.environ.get("PIN_CONFIGS", "8:1:2,4:1:1").split(",")
]
STAGES = [
    tuple(s.split(":"))
    for s in os.environ.get(
        "PIN_STAGES",
        "glm53:4x4:10240,glm53:8x4:10240,glm53:8x4:5120,glm53_flash:4x4:10240,k3:4x4:2560,k3:8x4:5120,k27:4x4:5120",
    ).split(",")
]
SEEDS = [int(v) for v in os.environ.get("PIN_SEEDS", "1,2,3").split(",")]
# (family, parameter): the routings of each stage
DISTS = (
    [("zipf", s) for s in (0.8, 1.2, 1.5)]
    + [("lognormal", s) for s in (0.5, 1.0, 1.5)]
    + [("dirichlet", a) for a in (0.3, 1.0)]
    + [("hotk", (k, f)) for k in (1, 2, 3) for f in (0.3, 0.5)]
    + [("sparse", p) for p in (0.25, 0.5)]
    + [("bimodal", 4.0)]
)


def weights(dist, param, E, seed):
    torch.manual_seed(seed)
    if dist == "zipf":
        w = 1.0 / torch.arange(1, E + 1, dtype=torch.float64) ** param
        return w[torch.randperm(E)]
    if dist == "lognormal":
        return torch.exp(param * torch.randn(E, dtype=torch.float64))
    if dist == "dirichlet":
        return torch.distributions.Dirichlet(torch.full((E,), param, dtype=torch.float64)).sample()
    if dist == "hotk":
        k, f = param
        k = min(k, max(1, E - 1))
        w = torch.full((E,), (1 - f) / (E - k), dtype=torch.float64)
        w[torch.randperm(E)[:k]] = f / k
        return w
    if dist == "sparse":
        m = (torch.rand(E) >= param).double()
        if m.sum() == 0:
            m[0] = 1
        return m
    if dist == "bimodal":
        w = torch.ones(E, dtype=torch.float64)
        w[torch.randperm(E)[: max(1, E // 4)]] = param
        return w
    raise ValueError(dist)


def counts_for(dist, param, md, pc, chunk, seed):
    E = pc["epc"]
    total = sum(T.cases.uniform_counts(md["E"], md["K"], E, chunk, 1))
    if dist == "uniform":
        return T.cases.uniform_counts(md["E"], md["K"], E, chunk, 1)
    w = weights(dist, param, E, seed)
    return [min(chunk, int(v)) for v in (w / w.sum() * total).round()]


@pytest.mark.timeout(3400)
@pytest.mark.parametrize("device_params", T.DEVICE_PARAMS, indirect=True)
@pytest.mark.parametrize("model,stage,chunk", STAGES, ids=lambda v: str(v))
def test_pin_sweep2(device, model, stage, chunk):
    chunk = int(chunk)
    md, pc = T.cases.MODELS[model], T.cases.per_chip(model, stage, chunk)
    E, NG, H = pc["epc"], md["E"], md["H"]
    gids = [(NG // E) * e + 1 for e in range(E)]
    op = T.weights_py.FlatRoutedExpert(
        device, "uninitialized", m=chunk, H=H, I=md["I"], gids=[gids], n_global=NG, act=md["act"], pin=1
    )
    base_layout = op.layout
    routings = [("uniform", 0, 0)] + [(f"{d}:{p}", seed, (d, p)) for d, p in DISTS for seed in SEEDS]
    inputs = {}
    for name, seed, dp in routings:
        counts = counts_for(*(("uniform", 0) if dp == 0 else dp), md, pc, chunk, seed)
        offs, o = [], 0
        for c in counts:
            offs.append(o)
            o += -(-c // 32) * 32
        c_, r_ = torch.zeros(1, NG, dtype=torch.int32), torch.zeros(1, NG, dtype=torch.int32)
        for e, gid in enumerate(gids):
            c_[0, gid], r_[0, gid] = counts[e], offs[e]
        x = torch.zeros(o + 64, H)
        inputs[(name, seed)] = (
            T._rm(x, ttnn.bfloat16, device),
            T._rm(c_, ttnn.uint32, device),
            T._rm(r_, ttnn.uint32, device),
        )
    for ratio, pin, cold, hot in CONFIGS:
        op.layout = T.weights_py.flat_layout(
            base_layout, pin_min_ratio=ratio, pin_cold_sub_blocks=cold, pin_hot_experts=hot
        )
        op.pin = pin
        for name, seed, _ in routings:
            args = inputs[(name, seed)]
            ttnn.deallocate(op(*args))

            def run():
                for _ in range(PERF_RUNS):
                    ttnn.deallocate(op(*args))

            t = op_device_times(device, run, T.FLAT_OPS)["flat_routed_expert"][-PERF_RUNS:]
            logger.info(f"PINSW2 {model} {stage} {chunk} {name}/{seed} {ratio}:{pin}:{cold}:{hot}: {median_us(t):.1f}")
    op.close()
