# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Dispatch cost of the prefill ttnn op sequence and what a trace saves: the pre-route segment of a GDN layer (GR attn ->
all-gather -> GDN -> reduce-scatter -> inject -> GR mlp -> router matmul, ~90 ops) run eagerly vs captured once as a
ttnn trace and replayed. Inputs / GDN state live in fixed tensors (state copied back in place). Checks the replay
equals the eager run bitwise, prints per-segment ms (eager synced, eager enqueue-only, replay).

  SNAPSHOT=1 tools/devjob.sh pf_trace 600 python models/autoports/qwen_qwen4_35b_a3b/tests/test_prefill_trace.py --S 512 2048
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

import ttnn  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh  # noqa: E402

GOLD = "/home/ubuntu/bringup/ref/goldens/prefill_S4096"


def seg(pf, L, r, S, carry):
    """pre-route segment; returns (r_mid, x_mlp, c_mlp, logits) without freeing the inputs r"""
    w = pf.w[L]
    x, c = pf.gr(r, (L, "attn"), w["attn_wdi"], w["attn_wu"])
    x16 = ttnn.typecast(x, ttnn.bfloat16)
    ttnn.deallocate(x)
    xa = pf.gather(x16)
    ttnn.deallocate(x16)
    yp = pf.gdn(L, xa, S, carry, persist=True)
    ttnn.deallocate(xa)
    y = pf.rscatter(yp)
    ttnn.deallocate(yp)
    Sl = y.shape[-2]
    r2 = []
    for b in range(4):
        cb = ttnn.slice(c, [0, 0, 0, b], [1, 1, Sl, b + 1])
        r2.append(ttnn.add(r[b], ttnn.multiply(y, cb), memory_config=PF.DRAM))
    ttnn.deallocate(y)
    ttnn.deallocate(c)
    x2, c2 = pf.gr(r2, (L, "mlp"), w["mlp_wdi"], w["mlp_wu"])
    x2b = ttnn.typecast(x2, ttnn.bfloat16)
    lg = ttnn.matmul(x2b, w["router"], dtype=ttnn.float32, compute_kernel_config=PF._cfg()[pf.o.router_fid],
                     memory_config=PF.DRAM)  # fmt: skip
    ttnn.deallocate(x2b)
    return r2, x2, c2, lg


def free(outs):
    r2, x2, c2, lg = outs
    for t in r2 + [x2, c2, lg]:
        ttnn.deallocate(t)


def host(outs):
    r2, x2, c2, lg = outs
    return [PF.chips(t) for t in r2 + [x2, c2, lg]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, nargs="+", default=[512, 2048])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--trace-mb", type=int, default=256)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    L = 0
    g = torch.load(os.path.join(GOLD, f"layer_{L:02d}.pt"))
    mesh = open_mesh(trace_region_size=a.trace_mb << 20)
    res = {}
    ok = True
    try:
        pf = PF.Prefill(mesh, layers=[L], head=False)
        for S in a.S:
            Sp = S
            r = pf.stream_in(g["stream_in"][:S], Sp)
            st0 = (torch.zeros(1, 8, 128, 128), torch.zeros(1, 3, PF.H))
            carry = PF.Carry()
            carry.gdn[L] = dict(S=PF.up_rep(mesh, st0[0], ttnn.float32),
                                hist=PF.up_rep(mesh, st0[1], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT))  # fmt: skip
            h0 = [ttnn.from_torch(st0[0], dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                  mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)),
                  ttnn.from_torch(st0[1], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                                  mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))]  # fmt: skip

            def reset():
                ttnn.copy_host_to_device_tensor(h0[0], carry.gdn[L]["S"])
                ttnn.copy_host_to_device_tensor(h0[1], carry.gdn[L]["hist"])

            free(seg(pf, L, r, S, carry))  # compile
            reset()
            eager = seg(pf, L, r, S, carry)
            ref = host(eager) + [PF.chips(carry.gdn[L]["S"])]
            free(eager)
            # eager timing (synced per segment) and enqueue-only time
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            enq = 0.0
            for _ in range(a.iters):
                te = time.perf_counter()
                o = seg(pf, L, r, S, carry)
                enq += time.perf_counter() - te
                free(o)
                ttnn.synchronize_device(mesh)
            t_eager = (time.perf_counter() - t0) / a.iters
            # trace
            reset()
            ttnn.synchronize_device(mesh)
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            outs = seg(pf, L, r, S, carry)
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            reset()
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            got = host(outs) + [PF.chips(carry.gdn[L]["S"])]
            eq = all(torch.equal(x.float(), y.float()) for gl, rl in zip(got, ref) for x, y in zip(gl, rl))
            ok = ok and eq
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            for _ in range(a.iters):
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            t_tr = (time.perf_counter() - t0) / a.iters
            ttnn.release_trace(mesh, tid)
            res[S] = dict(eager_ms=t_eager * 1e3, enqueue_ms=enq / a.iters * 1e3, trace_ms=t_tr * 1e3, equal=eq)
            print(f"S {S}: pre-route segment (GDN layer) eager {t_eager * 1e3:.2f} ms (host enqueue "
                  f"{enq / a.iters * 1e3:.2f} ms), trace replay {t_tr * 1e3:.2f} ms; replay == eager: {eq}")  # fmt: skip
            for t in r:
                ttnn.deallocate(t)
    finally:
        close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
