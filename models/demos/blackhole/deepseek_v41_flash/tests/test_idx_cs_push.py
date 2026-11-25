# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DSV41_IDX_CS_PUSH: cs_merge_fast with the push-gather (tt/idx_push.py) vs the stock all_gather merge: BIT-IDENTICAL ids (several launches, different data each, ragged valid lengths), then traced us/call of both.
One mesh row (1x8, a slot) is enough: the merge is per mesh row. Env: DSV41_CSP_N (local slots per column, default 4096), DSV41_CSP_R (comma list rows, default 4,16), DSV41_CSP_REPS."""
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
NLOC = int(os.environ.get("DSV41_CSP_N", "4096"))
RS = [int(x) for x in os.environ.get("DSV41_CSP_R", "4,16").split(",")]
REPS = int(os.environ.get("DSV41_CSP_REPS", "15"))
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


@pytest.mark.parametrize("mesh_device", [(1, 8)], indirect=True)
@pytest.mark.parametrize("device_params", DEV, indirect=True)
@pytest.mark.timeout(3600)
@torch.no_grad()
def test_cs_push(mesh_device):
    md = mesh_device
    rows, cols = tuple(md.shape)
    mc, ccl = mesh_1x8(), CCLManager(md, num_links=2, topology=ttnn.Topology.Ring)
    ix = _Ix(md, NLOC, ccl, mc)
    consts = _cs_consts(md, NLOC)
    csh = ttnn.ShardTensor2dMesh(md, dims=(None, 0), mesh_shape=(rows, cols))
    bad = 0
    for R in RS:
        g = torch.Generator().manual_seed(R)
        ins = []
        for rep in range(4):
            s = (torch.randn(cols, R, 1, 1, NLOC, generator=g) * 3 + 4).to(torch.bfloat16)  # per column
            s = s.reshape(cols * R, 1, 1, NLOC)
            ins.append(s)
        vlt = torch.full((cols, 1, 1, 1), NLOC, dtype=torch.int32)
        vl = ttnn.from_torch(
            vlt,
            device=md,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=csh,
        )
        devs = []
        for s in ins:
            # [cols*R,1,1,n] sharded over cols on dim 0 -> [R,1,1,n] per column
            devs.append(
                ttnn.from_torch(
                    s,
                    device=md,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=csh,
                )
            )
        res = {}
        for mode in ("0", "1"):
            os.environ["DSV41_IDX_CS_PUSH"] = mode
            outs = []
            for d in devs * 2:  # 8 launches in a row
                o = cs_merge_fast(ix, consts, d, R, NLOC, vl)
                outs.append(ttnn.to_torch(ttnn.get_device_tensors(o)[0]).clone())
                ttnn.synchronize_device(md)
            res[mode] = outs
            us = traced_us(md, lambda: cs_merge_fast(ix, consts, devs[0], R, NLOC, vl))
            print(f"CSP R={R} push={mode} traced {us:.1f} us/call", flush=True)
        for i, (a, b) in enumerate(zip(res["0"], res["1"])):
            if not torch.equal(a, b):
                bad += 1
                print(f"CSP MISMATCH R={R} launch {i}", flush=True)
        print(f"CSP R={R} identical={bad == 0}", flush=True)
    os.environ["DSV41_IDX_CS_PUSH"] = "0"
    assert bad == 0
