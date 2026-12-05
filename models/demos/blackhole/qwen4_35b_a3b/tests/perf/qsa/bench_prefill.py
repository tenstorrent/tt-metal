# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-QSA C2 timing (ONE chip via chips.sh): QSA prefill (ttnn/qsa_prefill.py) of ONE user slot, T tokens from position 0 (one chunk), chip (pair 0, head 0).
Per T: whole forward in trace replay (median / min us), the per-step eager breakdown (device sync around each step; median of ``--reps``), and the standalone SDPA
(8 q / 1 kv head, hd 256, causal, same program config) in trace replay = the model's number (``sdpa_model_us``: 0.82 ms at T = 4096, measured by b6-prefill e1).
T > 2051 times the DENSE-regime ops only (the numerics beyond 2051 need the sparse selection; see RESULT.md)."""
import argparse
import json
import statistics
import time

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.hcdense.bench_util import open_dev, trace_time
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.qsa import qsa_data as qd
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_prefill import QsaPrefill
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_stock import QsaChipStock, QsaShape

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--ts", default="512,1024,2048,4096")
ap.add_argument(
    "--p0", type=int, default=0
)  # > 0: the masked SDPA (history) variant, the history rows are whatever the pool holds
ap.add_argument("--cap", type=int, default=8320)
ap.add_argument("--reps", type=int, default=5)
ap.add_argument("--secs", type=float, default=1.0)
ap.add_argument("--user", type=int, default=5)
ap.add_argument("--trace", type=int, default=1)
ap.add_argument(
    "--sparse", type=int, default=1
)  # 1: T > 2051 runs the real selection path (index_q, score, topk, block_mask + masked SDPA)
ap.add_argument("--idx_pc", default="")
ap.add_argument("--mm_fp32", type=int, default=1)
ap.add_argument("--mm_cfg", default="auto")
ap.add_argument("--expand", default="matmul")
ap.add_argument("--glue", default="nlp")
a = ap.parse_args()
torch.set_num_threads(8)
rec = lambda d: (print(json.dumps(d), flush=True), open(a.out, "a").write(json.dumps(d) + "\n"))
w, cfg = qd.load_weights(3)
geom = cfg.per_chip(4).qsa
ws = w.chip_shard(geom, 0)
H = ws.dims.hidden_size
shape = QsaShape.from_dims(ws.dims, users=16, ctx=a.cap)
cos, sin = qd.rope_table_cfg(ws.dims, a.cap + 8)
dev = open_dev(400)
chain = QsaChipStock(dev, ws, shape, 0)
pre = QsaPrefill(
    dev,
    chain,
    ws,
    cos,
    sin,
    sparse=bool(a.sparse),
    idx_pc=tuple(int(x) for x in a.idx_pc.split(",")) if a.idx_pc else None,
    mm_fp32=bool(a.mm_fp32),
    mm_cfg=a.mm_cfg,
    expand=a.expand,
    glue=a.glue,
)
g = torch.Generator().manual_seed(1)
for T in [int(x) for x in a.ts.split(",")]:
    x = torch.randn(T, H, generator=g).bfloat16()
    xd = pre.upload(x, a.p0)
    base = dict(T=T, p0=a.p0, tp=pre._pad_rows(T))
    try:
        fn = lambda: pre.forward(xd, a.user, a.p0, T, sparse_ok=True)
        # per-step eager breakdown
        per = {}
        for r in range(a.reps + 1):
            for name, f in pre.steps(xd, a.user, a.p0, T):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                f()
                ttnn.synchronize_device(dev)
                if r:  # the first repetition warms the program cache
                    per.setdefault(name, []).append((time.perf_counter() - t0) * 1e6)
            ttnn.deallocate(pre.t.pop("out"))
            pre._free(*list(pre.t))
        steps = {k: round(statistics.median(v), 1) for k, v in per.items()}
        if a.sparse and T > 2051:
            pre.op_times = {}
            for name, f in pre.steps(xd, a.user, a.p0, T):
                f()
            ttnn.deallocate(pre.t.pop("out"))
            pre._free(*list(pre.t))
            rec(dict(event="block_mask_ops_us", T=T, **{k: round(v, 1) for k, v in pre.op_times.items()}))
            pre.op_times = None
        rec(dict(event="steps_eager_us", **base, **steps, total=round(sum(steps.values()), 1)))
        if a.trace:
            rec(dict(event="forward_trace", **base, **trace_time(dev, fn, reps=2, secs=a.secs, replays=2)))
        # standalone SDPA = the model number (b6 e1_scan config)
        nq = ws.dims.query_heads
        q, k, v = (
            ttnn.from_torch(
                torch.randn(1, n, pre._pad_rows(T), 256).bfloat16(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
            )
            for n in (nq, 1, 1)
        )
        pc = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=(pre.grid.x, pre.grid.y),
            q_chunk_size=256,
            k_chunk_size=256,
            exp_approx_mode=True,
        )
        sd = lambda: ttnn.transformer.scaled_dot_product_attention(
            q, k, v, is_causal=True, program_config=pc, compute_kernel_config=pre.ckc_sdpa
        )
        if pre._pad_rows(T) % 256 == 0:
            rec(dict(event="sdpa_standalone", **base, **trace_time(dev, sd, reps=2, secs=a.secs, replays=2)))
        for t in (q, k, v):
            ttnn.deallocate(t)
    except Exception as e:  # noqa
        rec(dict(event="error", **base, error=str(e).splitlines()[0][:400]))
        raise
    ttnn.deallocate(xd)
pre.close()
chain.close()
ttnn.close_mesh_device(dev)
