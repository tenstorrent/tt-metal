# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-QSA: stock ttnn.transformer.sparse_sdpa gather rate at the Qwen4 per-chip QSA shape (ONE chip, via chips.sh).

q [1,32 heads(8 live),S,512] = [0(256) | q(256)], kv pool [1,1,users*C,512] bf16 = [V|K] rows, indices [1,1,S,TOPK] u32
(512 random blocks x4 + 3 tail tokens + sentinels per live row). One JSON line per config: trace-replay us (median/min),
GB/s on the gathered bytes users*2051*1024, PCC vs torch on 3 rows. layout=user: row u*C+t; layout=pos: row t*users+u.
"""
import argparse
import json

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev, pcc, trace_time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--S", default="16,32")
ap.add_argument("--topk", default="2080")
ap.add_argument("--chunk", default="32")
ap.add_argument("--layout", default="user")
ap.add_argument("--qmem", default="dram")
ap.add_argument("--ctx", type=int, default=8192)
ap.add_argument("--users", type=int, default=16)
ap.add_argument("--cap", type=int, default=8320)
ap.add_argument("--fid", default="HiFi4")
ap.add_argument("--fp32", type=int, default=1)
ap.add_argument("--fp8", type=int, default=0)  # 1: kv fp8_e4m3, 2: kv and q fp8_e4m3
ap.add_argument("--secs", type=float, default=1.0)
a = ap.parse_args()

HEADS, LIVE, D, VD = 32, 8, 512, 256
users, C, ctx = a.users, a.cap, a.ctx
g = torch.Generator().manual_seed(0)
dev = open_dev()
kv_t = torch.randn(users * C, D, generator=g).bfloat16()  # user layout
if a.layout == "pos":
    kv_t = kv_t.reshape(users, C, D).transpose(0, 1).reshape(C * users, D).contiguous()
kv = ttnn.from_torch(
    (kv_t.float() if a.fp8 else kv_t).reshape(1, 1, -1, D),
    dtype=ttnn.fp8_e4m3 if a.fp8 else ttnn.bfloat16,
    layout=ttnn.ROW_MAJOR_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)


def row_of(u, t):
    return u * C + t if a.layout == "user" else t * users + u


def make_idx(S, topk):
    idx = torch.full((S, topk), 0xFFFFFFFF, dtype=torch.int64)
    for u in range(min(users, S)):
        blocks = torch.randperm(ctx // 4, generator=g)[:512]
        toks = (blocks[:, None] * 4 + torch.arange(4)).flatten() if True else None
        toks = torch.cat([toks, torch.arange(ctx, ctx + 3)])
        rows = torch.tensor([row_of(u, int(t)) for t in toks]) if a.layout == "pos" else u * C + toks
        idx[u, : rows.numel()] = rows
    return idx


rows_out = []
for S in [int(s) for s in a.S.split(",")]:
    for topk in [int(s) for s in a.topk.split(",")]:
        for chunk in [int(s) for s in a.chunk.split(",")]:
            if topk % chunk:
                continue
            idx_t = make_idx(S, topk)
            q_t = torch.zeros(1, HEADS, S, D)
            q_t[:, :LIVE, :users, VD:] = torch.randn(1, LIVE, min(S, users), VD, generator=g) * 0.5
            qmc = ttnn.L1_MEMORY_CONFIG if a.qmem == "l1" else ttnn.DRAM_MEMORY_CONFIG
            q = ttnn.from_torch(
                q_t.float() if a.fp8 == 2 else q_t.bfloat16(),
                dtype=ttnn.fp8_e4m3 if a.fp8 == 2 else ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=dev,
                memory_config=qmc,
            )
            idx = ttnn.from_torch(
                idx_t.reshape(1, 1, S, topk).to(torch.int64).to(torch.uint32)
                if False
                else idx_t.reshape(1, 1, S, topk).to(torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            ckc = ttnn.init_device_compute_kernel_config(
                dev.arch(),
                math_fidelity=getattr(ttnn.MathFidelity, a.fid),
                math_approx_mode=False,
                fp32_dest_acc_en=bool(a.fp32),
                packer_l1_acc=False,
            )
            cfg = dict(
                fp8=a.fp8,
                S=S,
                topk=topk,
                chunk=chunk,
                layout=a.layout,
                qmem=a.qmem,
                ctx=ctx,
                users=users,
                fid=a.fid,
                fp32=a.fp32,
            )
            try:
                run = lambda: ttnn.transformer.sparse_sdpa(
                    q,
                    kv,
                    idx,
                    VD,
                    kv_format=ttnn.transformer.SparseKVFormat.FP8_E4M3
                    if a.fp8
                    else ttnn.transformer.SparseKVFormat.BF16,
                    scale=VD**-0.5,
                    k_chunk_size=chunk,
                    compute_kernel_config=ckc,
                )
                out = ttnn.to_torch(run())
                # torch reference on 3 live rows
                p = []
                for u in (0, users // 2, users - 1):
                    if u >= S:
                        continue
                    sel = idx_t[u][idx_t[u] != 0xFFFFFFFF].long()
                    kvs = kv_t[sel].float()
                    sc = (q_t[0, :, u, :].float() @ kvs.T) * VD**-0.5
                    ref = torch.softmax(sc, -1) @ kvs[:, :VD]
                    p.append(pcc(out[0, :LIVE, u, :], ref[:LIVE]))
                res = trace_time(dev, lambda: run(), reps=5, secs=a.secs, min_windows=8, replays=3)
                gathered = users * 2051 * D * 2
                res.update(
                    pcc_min=round(min(p), 6),
                    gather_MB=round(gathered / 1e6, 2),
                    GBps=round(gathered / (res["median_us"] * 1e3), 1),
                )
                cfg.update(res)
            except Exception as e:  # noqa
                cfg["error"] = str(e).splitlines()[0][:300]
            print(json.dumps(cfg), flush=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(cfg) + "\n")
            for t in (q, idx):
                ttnn.deallocate(t)
ttnn.close_mesh_device(dev)
