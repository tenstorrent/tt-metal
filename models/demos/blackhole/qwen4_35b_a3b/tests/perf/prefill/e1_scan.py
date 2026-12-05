# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B6 prefill shootout, E1 items 3 and 4 on ONE chip, trace replay (run ONLY via chips.sh run b6-prefill -- env PYTHONPATH=<worktree> python e1_scan.py ...):
  gdn : ttnn.transformer.chunk_gated_delta_rule (stock op, BH = users x value heads per chip, T tokens, WITH initial_state, fp32 final state out)
        at the TP4 shard (Hk4 Hv8), the TP2 shard (8/16) and the full width (16/32).
  sdpa: ttnn.transformer.scaled_dot_product_attention, causal, head_dim 256, 8 q / 1 kv head (TP4 shard) and 16 / 2 (full width), Q = K = T.
  hc  : the HC glue primitives on the [M, 8192] four-stream residual: rms_norm, the K=8192 N=288 'down|inject' and K=320 N=8192 'up' matmuls,
        and a bf16 elementwise mul / add on [M, 8192] (the unfused S0 glue is a chain of these).
One process per part; the first call of each part is a lone smoke (a single point).  L1 / config failures are recorded as errors."""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

import torch

import ttnn

ap = argparse.ArgumentParser()
ap.add_argument("part", choices=["gdn", "sdpa", "hc"])
ap.add_argument("--out", required=True)
ap.add_argument("--ts", default="256,512,1024,2048,4096")
ap.add_argument("--users", default="1,2,4,8")
ap.add_argument("--heads", default="8,16,32")  # value heads per chip: 8 = TP4 shard, 16 = TP2, 32 = full width
ap.add_argument("--max-bh", type=int, default=64)
ap.add_argument("--no-state", action="store_true")
ap.add_argument(
    "--form",
    default="flat",
    choices=["flat", "rank4"],
    help="flat = raw q/k/v token-major [B,T,H*128] (the op normalizes q/k in-kernel, no head-split permutes); rank4 = [B,T,H,128] pre-normalized",
)
ap.add_argument(
    "--pc",
    default="default",
    choices=["default", "fused", "phased", "mono"],
    help="gdn program config (default = the op's own dispatch)",
)
ap.add_argument("--secs", type=float, default=0.4)
ap.add_argument("--chunks", default="128:128,128:256,256:256")  # sdpa q:k chunk sizes to try
ap.add_argument("--ms", default="128,256,512,1024,2048,4096,8192")  # hc rows
a = ap.parse_args()
stop = False
signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__("stop", True))
fo = open(a.out, "a")
commit = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"],
    capture_output=True,
    text=True,
    cwd=os.path.dirname(os.path.abspath(__file__)),
).stdout.strip()


def rec(**k):
    s = json.dumps({"commit": commit, "chips": os.environ.get("TT_VISIBLE_DEVICES"), "part": a.part, **k})
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


def err(e):
    return " | ".join(l.strip() for l in str(e).splitlines() if l.strip() and not l.lstrip().startswith("---"))[:300]


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=256 << 20)
rec(ev="open", argv=" ".join(sys.argv[1:]), grid=str(mesh.compute_with_storage_grid_size()))


def trace_time(fn, inner, secs, replays=2):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(inner):
        out = fn()
        if out is not None:
            for o in out if isinstance(out, (tuple, list)) else (out,):
                ttnn.deallocate(o)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    wins, t_end = [], time.time() + secs
    while (time.time() < t_end or len(wins) < 5) and not stop:
        t0 = time.perf_counter()
        for _ in range(replays):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        wins.append((time.perf_counter() - t0) / (replays * inner) * 1e6)
    ttnn.release_trace(mesh, tid)
    wins.sort()
    return round(wins[len(wins) // 2], 2), round(wins[0], 2), len(wins)


def up(t, dtype, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


try:
    if a.part == "gdn":
        c = 32
        ii, jj = torch.arange(32).unsqueeze(1), torch.arange(32).unsqueeze(0)
        lo_i, lo_j = ii < 16, jj < 16
        masks = torch.cat([(lo_i & lo_j).float(), (~lo_i & ~lo_j).float(), (~lo_i & lo_j).float()], dim=1)
        consts = [
            up(t.reshape(1, 1, *t.shape), ttnn.float32)
            for t in (torch.eye(c), torch.tril(torch.ones(c, c)), torch.ones(c, c), masks)
        ]
        eye, tril, ones, masks_t = consts
        for hv in (int(v) for v in a.heads.split(",")):
            hk = hv // 2
            for B in (int(v) for v in a.users.split(",")):
                if B * hv > a.max_bh:
                    continue
                for T in (int(v) for v in a.ts.split(",")):
                    if stop:
                        break
                    base = dict(
                        ev="gdn", form=a.form, pc=a.pc, B=B, Hv=hv, Hk=hk, T=T, BH=B * hv, initial_state=not a.no_state
                    )
                    try:
                        q = torch.nn.functional.normalize(torch.randn(B, T, hk, 128), dim=-1)
                        k = torch.nn.functional.normalize(torch.randn(B, T, hk, 128), dim=-1)
                        v = torch.randn(B, T, hv, 128)
                        if a.form == "flat":
                            q, k, v = q.reshape(B, T, hk * 128), k.reshape(B, T, hk * 128), v.reshape(B, T, hv * 128)
                        beta = torch.sigmoid(torch.randn(B, T, hv))
                        g = -torch.nn.functional.softplus(torch.randn(B, T, hv)) * 0.5
                        s0 = 0.1 * torch.randn(B, hv, 128, 128)
                        tq, tk, tv = (
                            up(q.bfloat16(), ttnn.bfloat16),
                            up(k.bfloat16(), ttnn.bfloat16),
                            up(v.bfloat16(), ttnn.bfloat16),
                        )
                        tg, tb = up(g, ttnn.float32), up(beta, ttnn.float32)
                        ts0 = None if a.no_state else up(s0, ttnn.float32)

                        pcfg = {
                            "default": None,
                            "fused": ttnn.ChunkGdnFusedProgramConfig(),
                            "phased": ttnn.ChunkGdnPhasedProgramConfig(),
                            "mono": ttnn.ChunkGdnMonoProgramConfig(),
                        }[a.pc]

                        def op():
                            return ttnn.transformer.chunk_gated_delta_rule(
                                tq,
                                tk,
                                tv,
                                tg,
                                tb,
                                initial_state=ts0,
                                output_final_state=True,
                                chunk_size=c,
                                eye=eye,
                                tril=tril,
                                ones=ones,
                                masks=masks_t,
                                program_config=pcfg,
                                **(dict(num_key_heads=hk, output_head_major=True) if a.form == "flat" else {}),
                            )

                        med, mn, nw = trace_time(op, 2, a.secs, replays=2)
                        rec(
                            **base,
                            median_us=med,
                            min_us=mn,
                            windows=nw,
                            us_per_head_chunk=round(med / (B * hv * max(1, T // 32)), 4),
                        )
                        for t in (tq, tk, tv, tg, tb, ts0):
                            if t is not None:
                                ttnn.deallocate(t)
                    except Exception as e:
                        rec(**base, error=err(e))
    elif a.part == "sdpa":
        cfgk = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=True,
            fp32_dest_acc_en=False,
            packer_l1_acc=False,
        )
        grid = mesh.compute_with_storage_grid_size()
        for nq, nkv in ((8, 1), (16, 2)):
            for T in (int(v) for v in a.ts.split(",")):
                q, k, v = (up(torch.randn(1, n, T, 256).bfloat16(), ttnn.bfloat16) for n in (nq, nkv, nkv))
                best = None
                for ch in a.chunks.split(","):
                    if stop:
                        break
                    qc, kc = (int(x) for x in ch.split(":"))
                    base = dict(ev="sdpa", nq=nq, nkv=nkv, T=T, hd=256, q_chunk=qc, k_chunk=kc, causal=True)
                    try:
                        pc = ttnn.SDPAProgramConfig(
                            compute_with_storage_grid_size=(grid.x, grid.y),
                            q_chunk_size=qc,
                            k_chunk_size=kc,
                            exp_approx_mode=True,
                        )
                        op = lambda: ttnn.transformer.scaled_dot_product_attention(
                            q, k, v, is_causal=True, program_config=pc, compute_kernel_config=cfgk
                        )
                        med, mn, nw = trace_time(op, 2, a.secs, replays=2)
                        flops = 2.0 * 2 * nq * T * T * 256 / 2  # causal half of QK^T and PV
                        rec(**base, median_us=med, min_us=mn, windows=nw, tflops_causal=round(flops / med / 1e6, 1))
                    except Exception as e:
                        rec(**base, error=err(e))
                for t in (q, k, v):
                    ttnn.deallocate(t)
    else:  # hc
        ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
            packer_l1_acc=False,
        )
        w_down = up(torch.randn(1, 1, 8192, 288).bfloat16() * 0.02, ttnn.bfloat16)
        w_up = up(torch.randn(1, 1, 320, 8192).bfloat16() * 0.02, ttnn.bfloat16)
        gamma = up(torch.rand(1, 1, 1, 8192).bfloat16(), ttnn.bfloat16)
        for M in (int(v) for v in a.ms.split(",")):
            if stop:
                break
            x = up(torch.randn(1, 1, M, 8192).bfloat16(), ttnn.bfloat16)
            y = up(torch.randn(1, 1, M, 8192).bfloat16(), ttnn.bfloat16)
            p = up(torch.randn(1, 1, M, 320).bfloat16(), ttnn.bfloat16)
            prims = {
                "rms_norm_8192": lambda: ttnn.rms_norm(x, epsilon=1e-6, weight=gamma, compute_kernel_config=ckc),
                "mm_down_8192x288": lambda: ttnn.matmul(
                    x, w_down, compute_kernel_config=ckc, memory_config=ttnn.DRAM_MEMORY_CONFIG
                ),
                "mm_up_320x8192": lambda: ttnn.matmul(
                    p, w_up, compute_kernel_config=ckc, memory_config=ttnn.DRAM_MEMORY_CONFIG
                ),
                "mul_8192": lambda: ttnn.multiply(x, y, memory_config=ttnn.DRAM_MEMORY_CONFIG),
                "add_8192": lambda: ttnn.add(x, y, memory_config=ttnn.DRAM_MEMORY_CONFIG),
            }
            for name, fn in prims.items():
                base = dict(ev="hc", M=M, prim=name)
                try:
                    med, mn, nw = trace_time(fn, 4, a.secs, replays=2)
                    rec(**base, median_us=med, min_us=mn, windows=nw)
                except Exception as e:
                    rec(**base, error=err(e))
            for t in (x, y, p):
                ttnn.deallocate(t)
finally:
    ttnn.close_mesh_device(mesh)
