# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""fz_sdpa: the column-sharded indexer selection at long context on the 4x8 mesh (fabric ring; every mesh row runs the same R rows over
its 8 columns, as served), per stage, traced us per call.

The served decode at ~100k context runs, per index layer, after the local scores: topk_large_indices (local top-512 of the column's slots)
-> cs_cand_pk (pack values + global ids) -> idx_push (fabric push of the 8 candidate lists to every column) -> cs_sel3 (wait for the 8
lists, merge top-512, ascending ids). PROFILE (perf292 pf8x131, B=8 k=3 at 100k): 57 + 31 + 5 + 164 us per index layer.
Here, for every context in FZI_CTX and ratio in FZI_RATIO (local slots n = ctx / ratio / 8, id range of the 1M-context slab):
  chain    cs_merge_fast as served (push + sel3)
  topk     the local topk_large_indices alone
  candpk   cs_cand_pk alone
  sel3_sN  push + cs_sel3 with DSV41_SEL3_STAGE = N (0: flag wait + reads only, 1: + bisection, 2: + id puts, 3: full)
  chainN   the chain without sel3's work past stage N
Env: FZI_CTX (32768,100000,500000), FZI_RATIO (1,2), FZI_R (8), FZI_REPS (15), FZI_INNER (10). Prints FZI lines.
"""
import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt.indexer import _cs_consts
from models.demos.blackhole.deepseek_v41_flash.tt.indexer_colshard import cs_cand_pk, cs_merge_fast
from models.demos.gpt_oss.config import mesh_4x8
from models.demos.gpt_oss.tt.ccl import CCLManager

TOPK = 512
CTX = [int(v) for v in os.environ.get("FZI_CTX", "32768,100000,500000").split(",")]
RATIOS = [int(v) for v in os.environ.get("FZI_RATIO", "1,2").split(",")]
R = int(os.environ.get("FZI_R", "8"))
SCORES = os.environ.get("FZI_SCORES", "randn,zeros").split(",")
REPS = int(os.environ.get("FZI_REPS", "15"))
INNER = int(os.environ.get("FZI_INNER", "10"))
DEV = [
    {
        "l1_small_size": 16384,
        "fabric_config": ttnn.FabricConfig.FABRIC_1D_RING,
        "trace_region_size": 100_000_000,
        **({"worker_l1_size": int(os.environ["DSV41_HARNESS_WL1"])} if os.environ.get("DSV41_HARNESS_WL1") else {}),
    }
]


class _Ix:
    def __init__(self, md, n_local, ccl, mc):
        self.md, self.topk, self.cols, self.n_alloc, self.ccl, self.mc = md, TOPK, int(md.shape[1]), n_local, ccl, mc


def traced_us(md, fn):
    fn()
    ttnn.synchronize_device(md)
    tid = ttnn.begin_trace_capture(md, cq_id=0)
    for _ in range(INNER):
        fn()
    ttnn.end_trace_capture(md, tid, cq_id=0)
    ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
    ttnn.synchronize_device(md)
    ts = []
    for _ in range(REPS):
        t = time.perf_counter()
        ttnn.execute_trace(md, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(md)
        ts.append((time.perf_counter() - t) / INNER * 1e6)
    ttnn.release_trace(md, tid)
    return statistics.median(ts)


@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("device_params", DEV, indirect=True)
@torch.no_grad()
def test_fzs_idx_long(mesh_device):
    from models.demos.blackhole.deepseek_v41_flash.tt import idx_push

    md = mesh_device
    rows, cols = tuple(md.shape)
    mc, ccl = mesh_4x8(), CCLManager(md, num_links=2, topology=ttnn.Topology.Ring)
    csh = ttnn.ShardTensor2dMesh(md, dims=(None, 0), mesh_shape=(rows, cols))
    up = lambda t, dt: ttnn.from_torch(
        t, device=md, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=csh
    )
    os.environ["DSV41_IDX_CS_PUSH"] = os.environ["DSV41_IDX_SEL3"] = "1"
    g = torch.Generator().manual_seed(11)
    nbad = [0]
    for ratio in RATIOS:
        n_alloc = (
            -(-(1048576 // ratio + 32) // 32) * 32 // cols
        )  # (the 1M-context slab: the id range of the bitmap sort)
        n_alloc = -(-n_alloc // 32) * 32
        for ctx in CTX:
            n = max(1024, -(-(ctx // ratio) // (cols * 32)) * 32)
            ix = _Ix(md, n_alloc, ccl, mc)
            consts = _cs_consts(md, n_alloc)
            for sc in SCORES:
                if sc == "zeros":  # every score equal: an all-zero index-key slab, as the round harnesses build it
                    x = torch.zeros(cols * R, 1, 1, n, dtype=torch.bfloat16)
                else:
                    x = (torch.randn(cols * R, 1, 1, n, generator=g) * 3 + 4).to(
                        torch.bfloat16
                    )  # (column c: rows c*R..)
                d = up(x, ttnn.bfloat16)
                vl = up(torch.full((cols, 1, 1, 1), n, dtype=torch.int32), ttnn.uint32)
                tag = f"scores={sc} ratio={ratio} ctx={ctx} n_local={n} R={R}"
                res = {}
                res["chain"] = traced_us(md, lambda: cs_merge_fast(ix, consts, d, R, n, vl))
                sr4 = ttnn.reshape(d, [1, 1, R, n])
                res["topk"] = traced_us(
                    md, lambda: ttnn.experimental.topk_large_indices(sr4, k=TOPK, valid_length_tensor=vl)
                )
                lids = ttnn.experimental.topk_large_indices(sr4, k=TOPK, valid_length_tensor=vl)
                lids = ttnn.reshape(
                    lids if lids.dtype == ttnn.uint32 else ttnn.typecast(lids, ttnn.uint32), [R, 1, 1, TOPK]
                )
                res["candpk"] = traced_us(md, lambda: cs_cand_pk(d, lids, consts["col_u32"], cols))
                pk = cs_cand_pk(d, lids, consts["col_u32"], cols)
                for st in (0, 1, 2, 3):
                    os.environ["DSV41_SEL3_STAGE"] = str(st)

                    def ps():
                        p = idx_push.get_push(md, R, TOPK)
                        p(pk)
                        return idx_push.cs_sel3(p, TOPK, n_alloc * cols)

                    res[f"push_sel3_s{st}"] = traced_us(md, ps)
                    res[f"chain_s{st}"] = traced_us(md, lambda: cs_merge_fast(ix, consts, d, R, n, vl))
                os.environ["DSV41_SEL3_STAGE"] = "3"
                # levers: ids bit-exact against the stock chain (every chip), traced chain time
                os.environ["DSV41_FZ_SDPA_CANDPK"] = os.environ["DSV41_FZ_SDPA_SEL3N"] = "0"
                ref = [
                    ttnn.to_torch(t).clone() for t in ttnn.get_device_tensors(cs_merge_fast(ix, consts, d, R, n, vl))
                ]
                for arm, (cp, s3) in {"candpk": ("1", "0"), "sel3n": ("0", "1"), "both": ("1", "1")}.items():
                    os.environ["DSV41_FZ_SDPA_CANDPK"], os.environ["DSV41_FZ_SDPA_SEL3N"] = cp, s3
                    got = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(cs_merge_fast(ix, consts, d, R, n, vl))]
                    ok = all(torch.equal(a, b) for a, b in zip(ref, got))
                    nbad[0] += not ok
                    res[f"lever_{arm}"] = traced_us(md, lambda: cs_merge_fast(ix, consts, d, R, n, vl))
                    res[f"exact_{arm}"] = float(ok)
                os.environ["DSV41_FZ_SDPA_CANDPK"] = os.environ["DSV41_FZ_SDPA_SEL3N"] = "0"
                print("FZI " + tag + " " + " ".join(f"{k}={v:.1f}" for k, v in res.items()), flush=True)
    print(f"FZI_DONE inexact={nbad[0]}", flush=True)
    assert nbad[0] == 0
