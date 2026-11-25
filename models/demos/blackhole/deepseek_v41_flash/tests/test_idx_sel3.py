# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSV41_IDX_SEL3: cs_merge_fast with the fused wait + merge top-k + final stage (tt/idx_push.cs_sel3, push-gather) vs the stock chain (all_gather x2, topk_large_indices, cs_final): BIT-IDENTICAL ids on tie-heavy
distributions (all-equal, +-0, few levels of both signs, -inf tails with fewer than K finite candidates, ragged valid lengths, many seeds, launches back to back), then traced us/call of stock, port 1 (push) and sel3.
One mesh row (1x8, a slot). Env: DSV41_SEL3_N (local slots per column, default 4096), DSV41_SEL3_R (rows list, default 4,16), DSV41_SEL3_SEEDS (default 6), DSV41_SEL3_REPS."""
import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.indexer import _cs_consts
from models.demos.blackhole.deepseek_v41_flash.tt.indexer_colshard import cs_merge_fast
from models.demos.gpt_oss.config import mesh_1x8
from models.demos.gpt_oss.tt.ccl import CCLManager

TOPK = 512
NLOC = int(os.environ.get("DSV41_SEL3_N", "4096"))
RS = [int(x) for x in os.environ.get("DSV41_SEL3_R", "4,16").split(",")]
SEEDS = int(os.environ.get("DSV41_SEL3_SEEDS", "6"))
REPS = int(os.environ.get("DSV41_SEL3_REPS", "15"))
DEV = [{"l1_small_size": 16384, "fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "trace_region_size": 100_000_000}]


class _Ix:
    def __init__(self, md, n_local, ccl, mc):
        self.md, self.topk, self.cols, self.n_alloc, self.ccl, self.mc = md, TOPK, int(md.shape[1]), n_local, ccl, mc


def traced_us(md, fn, inner=10, reps=REPS):
    fn()
    ttnn.synchronize_device(md)
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    for _ in range(inner):
        fn()
    ttnn.end_trace_capture(md, tid, cq_id=0)
    ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(md)
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        ts.append((time.perf_counter() - t) / inner * 1e6)
    ttnn.release_trace(md, tid)
    return statistics.median(ts)


def gen(name, cols, R, g):
    """scores [cols, R, NLOC] float32 (rounded to bf16 later)"""
    shp = (cols, R, NLOC)
    if name == "randn":
        return torch.randn(shp, generator=g) * 3 + 4
    if name == "allpos":
        return torch.full(shp, 3.0)
    if name == "allneg":
        return torch.full(shp, -3.0)
    if name == "zeros":
        return torch.zeros(shp)
    if name == "pm0":
        return torch.where(torch.rand(shp, generator=g) < 0.5, torch.tensor(0.0), torch.tensor(-0.0))
    if name == "lev3":
        return torch.randint(0, 3, shp, generator=g).float()
    if name == "lev3neg":
        return -torch.randint(0, 3, shp, generator=g).float()
    if name == "lev8mix":
        return torch.randint(-4, 4, shp, generator=g).float()
    if name == "lev30":
        return torch.randint(0, 30, shp, generator=g).float()
    if name == "relu":  # relu'd scores: many exact zeros, a few positives
        return torch.relu(torch.randn(shp, generator=g) - 1.5)
    if name == "relu_neg0":  # -0.0 among the zeros
        x = torch.relu(torch.randn(shp, generator=g) - 1.5)
        return torch.where((x == 0) & (torch.rand(shp, generator=g) < 0.5), torch.tensor(-0.0), x)
    if name == "fewfinite":  # fewer than K finite candidates in total (-inf elsewhere)
        x = torch.randint(0, 4, shp, generator=g).float()
        x[:, :, 40:] = float("-inf")
        return x
    if name == "somefinite":  # between K and 8K finite candidates, ties
        x = torch.randint(0, 6, shp, generator=g).float()
        x[:, :, 150:] = float("-inf")
        return x
    if name == "tailinf_rand":
        x = torch.randn(shp, generator=g)
        x[:, :, 700:] = float("-inf")
        return x
    if name == "colskew":  # columns with different level sets: ties across columns
        x = torch.randint(0, 5, shp, generator=g).float()
        return x + torch.arange(cols).float().view(cols, 1, 1) * (torch.rand(1, 1, 1, generator=g) < 0.5)
    raise ValueError(name)


CASES = [
    "randn",
    "allpos",
    "allneg",
    "zeros",
    "pm0",
    "lev3",
    "lev3neg",
    "lev8mix",
    "lev30",
    "relu",
    "relu_neg0",
    "fewfinite",
    "somefinite",
    "tailinf_rand",
    "colskew",
]


@pytest.mark.parametrize("mesh_device", [(1, 8)], indirect=True)
@pytest.mark.parametrize("device_params", DEV, indirect=True)
@pytest.mark.timeout(3600)
@torch.no_grad()
def test_sel3(mesh_device):
    md = mesh_device
    rows, cols = tuple(md.shape)
    mc, ccl = mesh_1x8(), CCLManager(md, num_links=2, topology=ttnn.Topology.Ring)
    ix = _Ix(md, NLOC, ccl, mc)
    consts = _cs_consts(md, NLOC)
    csh = ttnn.ShardTensor2dMesh(md, dims=(None, 0), mesh_shape=(rows, cols))

    def up(t, dt):
        return ttnn.from_torch(
            t, device=md, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=csh
        )

    bad = 0
    ncase = 0
    for R in RS:
        g = torch.Generator().manual_seed(100 + R)
        for seed in range(SEEDS):
            for name in CASES:
                x = gen(name, cols, R, g).to(torch.bfloat16).reshape(cols * R, 1, 1, NLOC)
                vlt = torch.randint(TOPK, NLOC + 1, (cols, 1, 1, 1), generator=g).to(torch.int32)
                if seed % 2 == 0:
                    vlt[:] = NLOC
                d, vl = up(x, ttnn.bfloat16), up(vlt, ttnn.uint32)
                res = {}
                for mode, env in (("stock", ("0", "0")), ("sel3", ("1", "1"))):
                    os.environ["DSV41_IDX_CS_PUSH"], os.environ["DSV41_IDX_SEL3"] = env
                    outs = []
                    for _ in range(3):  # launches back to back
                        o = cs_merge_fast(ix, consts, d, R, NLOC, vl)
                        outs.append(ttnn.to_torch(ttnn.get_device_tensors(o)[0]).clone())
                        ttnn.synchronize_device(md)
                    res[mode] = outs
                ncase += 1
                for i, (a, b) in enumerate(zip(res["stock"], res["sel3"])):
                    if not torch.equal(a, b):
                        bad += 1
                        nd = int((a != b).sum())
                        print(f"SEL3 MISMATCH R={R} seed={seed} case={name} launch={i} ndiff={nd}", flush=True)
                        break
                for a in res["sel3"]:
                    if not torch.equal(a, res["sel3"][0]):
                        bad += 1
                        print(f"SEL3 NONDETERMINISTIC R={R} seed={seed} case={name}", flush=True)
                        break
        print(f"SEL3 R={R} cases={ncase} bad={bad}", flush=True)
        # timing: random scores
        x = (torch.randn(cols * R, 1, 1, NLOC, generator=g) * 3 + 4).to(torch.bfloat16)
        d = up(x, ttnn.bfloat16)
        vl = up(torch.full((cols, 1, 1, 1), NLOC, dtype=torch.int32), ttnn.uint32)
        for mode, env in (("stock", ("0", "0")), ("push", ("1", "0")), ("sel3", ("1", "1"))):
            os.environ["DSV41_IDX_CS_PUSH"], os.environ["DSV41_IDX_SEL3"] = env
            us = traced_us(md, lambda: cs_merge_fast(ix, consts, d, R, NLOC, vl))
            print(f"SEL3 R={R} {mode} traced {us:.1f} us/call", flush=True)
    os.environ["DSV41_IDX_CS_PUSH"] = os.environ["DSV41_IDX_SEL3"] = "0"
    assert bad == 0
