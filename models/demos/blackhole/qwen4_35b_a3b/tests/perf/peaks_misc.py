# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B1-PEAKS (c) matmul compute peak per fidelity / format and (d) launch / op-to-op floor, ONE chip, trace replay.
  compute: ttnn.matmul on compute-bound shapes (M,K,N large; 2D-mcast program config of decode_matmul.prefill_matmul_program_config
           or the auto config), TFLOPs = 2 M K N / time.
  floor:   (1) tiny ttnn ops (add / relu on one tile) per op in a 100-op trace and a 1/10/100-op slope fit (trace overhead = intercept);
           (2) an empty generic_op kernel on 1 / 8 / 64 / all cores (kernels/noop.cpp): launch cost vs core count.
One JSON line per measurement. Run via chips.sh (one chip)."""
import argparse
import importlib.util
import json
import os
import signal
import sys
import time
from pathlib import Path

import torch

import ttnn

KDIR = Path(__file__).parent / "kernels"
DM = "/home/ttuser/ssinghal/main/tt-metal/models/demos/blackhole/qwen38_flash_next/ttnn/decode_matmul.py"
spec = importlib.util.spec_from_file_location("decode_matmul", DM)
dm = importlib.util.module_from_spec(spec)
sys.modules["decode_matmul"] = dm
spec.loader.exec_module(dm)

ap = argparse.ArgumentParser()
ap.add_argument("which", choices=["compute", "floor", "bench"])
ap.add_argument("--out", required=True)
ap.add_argument("--secs", type=float, default=1.5)
ap.add_argument("--shapes", default="4096x4096x4096,8192x4096x4096,2048x8192x8192")  # MxKxN
ap.add_argument("--configs", default="auto,prefill")
ap.add_argument("--parts", default="tiny,noop")
ap.add_argument(
    "--bases", default="416x320x320,512x512x512,1024x1024x1024"
)  # bench: per-core MxKxN elements (tests/ttnn/unit_tests/benchmarks/test_benchmark.py)
ap.add_argument("--acc", default="0,1")  # fp32_dest_acc_en values for compute
a = ap.parse_args()
stop = False
signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__("stop", True))
fo = open(a.out, "a")


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=128 << 20)
grid = mesh.compute_with_storage_grid_size()
rec(ev="open", visible=os.environ.get("TT_VISIBLE_DEVICES"), grid=str(grid))


def trace_time(fn, inner, secs, replays=3):
    fn()
    ttnn.synchronize_device(mesh)
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(inner):
        out = fn()
        if out is not None:
            ttnn.deallocate(out)
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    wins = []
    t_end = time.time() + secs
    while (time.time() < t_end or len(wins) < 8) and not stop:
        t0 = time.perf_counter()
        for _ in range(replays):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        wins.append((time.perf_counter() - t0) / (replays * inner) * 1e6)
    ttnn.release_trace(mesh, tid)
    wins.sort()
    return round(wins[len(wins) // 2], 3), round(wins[0], 3), len(wins)


SUBBLOCKS = [
    (4, 2),
    (2, 4),
    (8, 1),
    (1, 8),
    (7, 1),
    (1, 7),
    (3, 2),
    (2, 3),
    (6, 1),
    (1, 6),
    (5, 1),
    (1, 5),
    (2, 2),
    (4, 1),
    (1, 4),
    (3, 1),
    (1, 3),
    (2, 1),
    (1, 2),
    (1, 1),
]


def subblock(mt, nt):
    return next(((h, w) for h, w in SUBBLOCKS if mt % h == 0 and nt % w == 0), (1, 1))


if a.which == "bench":
    # the repo's GEMM-FLOPS benchmark settings (tech_reports/GEMM_FLOPS): same dtype for both operands, math_approx_mode, no fp32 acc,
    # packer_l1_acc, NO_THROTTLE, whole grid, M = base_m * grid_y, K = base_k * grid_x, N = base_n * grid_x; oob = auto config, dram = tuned 2D mcast
    DT = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}
    combos = [("bf16", "HiFi4"), ("bf16", "HiFi2"), ("bf8", "HiFi2"), ("bf8", "LoFi"), ("bf4", "LoFi")]
    for base in a.bases.split(","):
        bm, bk, bn = (int(v) for v in base.split("x"))
        M, K, N = bm * grid.y, bk * grid.x, bn * grid.x
        xt, wt = torch.ones(1, 1, M, K), torch.randn(1, 1, K, N)
        for mode in ("oob", "dram"):
            for dn, fid in combos:
                if stop:
                    break
                base_rec = dict(ev="cfg", base=base, M=M, K=K, N=N, dtype=dn, fid=fid, mode=mode)
                try:
                    x = ttnn.from_torch(
                        xt, dtype=DT[dn], layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
                    )
                    w = ttnn.from_torch(
                        wt, dtype=DT[dn], layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
                    )
                    cfg = ttnn.WormholeComputeKernelConfig(
                        math_fidelity=getattr(ttnn.MathFidelity, fid),
                        math_approx_mode=True,
                        fp32_dest_acc_en=False,
                        packer_l1_acc=True,
                        throttle_level=ttnn.ThrottleLevel.NO_THROTTLE,
                    )
                    kw = dict(compute_kernel_config=cfg)
                    if mode == "dram":
                        pm, pn = M // grid.y // 32, N // grid.x // 32
                        sh, sw = subblock(pm, pn)
                        kw.update(
                            program_config=ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                                compute_with_storage_grid_size=(grid.x, grid.y),
                                in0_block_w=K // grid.x // 32,
                                out_subblock_h=sh,
                                out_subblock_w=sw,
                                out_block_h=pm,
                                out_block_w=pn,
                                per_core_M=pm,
                                per_core_N=pn,
                                transpose_mcast=False,
                                fused_activation=None,
                            ),
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            dtype=DT[dn],
                        )
                    med, mn, nw = trace_time(lambda: ttnn.matmul(x, w, **kw), 3, a.secs, replays=2)
                    flops = 2 * M * K * N
                    rec(
                        **base_rec,
                        median_us=med,
                        min_us=mn,
                        windows=nw,
                        TFLOPs_median=round(flops / med / 1e6, 1),
                        TFLOPs_min=round(flops / mn / 1e6, 1),
                    )
                    ttnn.deallocate(x)
                    ttnn.deallocate(w)
                except Exception as e:
                    rec(
                        **base_rec,
                        error=" | ".join(
                            l.strip() for l in str(e).splitlines() if l.strip() and not l.lstrip().startswith("---")
                        )[:400],
                    )
elif a.which == "compute":
    DT = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}
    combos = [("bf16", "bf16", f, acc) for f in ("HiFi4", "HiFi2", "LoFi") for acc in (False, True)]
    combos += [("bf16", "bf8", f, acc) for f in ("HiFi4", "HiFi2", "LoFi") for acc in (False, True)]
    combos += [("bf16", "bf4", f, acc) for f in ("HiFi2", "LoFi") for acc in (False, True)]
    combos = [c for c in combos if int(c[3]) in [int(v) for v in a.acc.split(",")]]
    for shp in a.shapes.split(","):
        M, K, N = (int(v) for v in shp.split("x"))
        xt, wt = torch.randn(1, 1, M, K), torch.randn(1, 1, K, N)
        flops = 2 * M * K * N
        for cfgname in a.configs.split(","):
            pcfg = (
                dm.prefill_matmul_program_config(mesh, M, K, N)
                if cfgname.startswith("pf") or cfgname == "prefill"
                else None
            )
            if (
                cfgname.startswith("pf") and cfgname != "prefill"
            ):  # pf<bw>: the prefill config with in0_block_w = bw (smaller L1 footprint, fp32 acc)
                pcfg = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=pcfg.compute_with_storage_grid_size,
                    in0_block_w=int(cfgname[2:]),
                    out_subblock_h=pcfg.out_subblock_h,
                    out_subblock_w=pcfg.out_subblock_w,
                    per_core_M=pcfg.per_core_M,
                    per_core_N=pcfg.per_core_N,
                    transpose_mcast=pcfg.transpose_mcast,
                    fused_activation=None,
                    fuse_batch=pcfg.fuse_batch,
                )
            for adt, wdt, fid, acc in combos:
                if stop:
                    break
                base = dict(ev="cfg", M=M, K=K, N=N, act=adt, wt=wdt, fid=fid, fp32_acc=acc, config=cfgname)
                try:
                    x = ttnn.from_torch(
                        xt, dtype=DT[adt], layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
                    )
                    w = ttnn.from_torch(
                        wt, dtype=DT[wdt], layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
                    )
                    cfg = ttnn.init_device_compute_kernel_config(
                        mesh.arch(),
                        math_fidelity=getattr(ttnn.MathFidelity, fid),
                        math_approx_mode=False,
                        fp32_dest_acc_en=acc,
                        packer_l1_acc=False,
                    )
                    kw = dict(memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=cfg)
                    if pcfg is not None:
                        kw["program_config"] = pcfg
                    med, mn, nw = trace_time(lambda: ttnn.matmul(x, w, **kw), 4, a.secs, replays=2)
                    rec(
                        **base,
                        median_us=med,
                        min_us=mn,
                        windows=nw,
                        TFLOPs_median=round(flops / med / 1e6, 1),
                        TFLOPs_min=round(flops / mn / 1e6, 1),
                    )
                    ttnn.deallocate(x)
                    ttnn.deallocate(w)
                except Exception as e:
                    rec(
                        **base,
                        error=" | ".join(
                            l.strip() for l in str(e).splitlines() if l.strip() and not l.lstrip().startswith("---")
                        )[:400],
                    )
else:
    # (1) tiny ttnn ops, trace length slope
    t = ttnn.from_torch(
        torch.randn(1, 1, 32, 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    t2 = ttnn.from_torch(
        torch.randn(1, 1, 32, 32),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    td = ttnn.to_memory_config(t, ttnn.DRAM_MEMORY_CONFIG)
    for name, fn in (
        {}
        if "tiny" not in a.parts
        else {
            "add_L1_32x32": lambda: ttnn.add(t, t2, memory_config=ttnn.L1_MEMORY_CONFIG),
            "relu_L1_32x32": lambda: ttnn.relu(t, memory_config=ttnn.L1_MEMORY_CONFIG),
            "add_DRAM_32x32": lambda: ttnn.add(td, td, memory_config=ttnn.DRAM_MEMORY_CONFIG),
        }
    ).items():
        for inner in (1, 10, 100):
            med, mn, nw = trace_time(fn, inner, a.secs, replays=max(1, 200 // inner))
            rec(ev="floor_tiny", op=name, ops_in_trace=inner, per_op_us_median=med, per_op_us_min=mn, windows=nw)
    # (2) empty generic_op kernel vs core count
    dmc = ttnn.DataMovementConfigDescriptor
    for ncores_x, ncores_y in () if "noop" not in a.parts else ((1, 1), (8, 1), (8, 8), (grid.x, grid.y)):
        ranges = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(ncores_x - 1, ncores_y - 1))})
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=str(KDIR / "noop.cpp"),
                    core_ranges=ranges,
                    compile_time_args=[],
                    runtime_args=[],
                    config=dmc(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_0),
                )
            ],
            semaphores=[],
            cbs=[],
        )
        for inner in (1, 10, 100):
            try:
                med, mn, nw = trace_time(
                    lambda: (ttnn.generic_op([t, t2], prog), None)[1], inner, a.secs, replays=max(1, 200 // inner)
                )
                rec(
                    ev="floor_noop",
                    cores=ncores_x * ncores_y,
                    ops_in_trace=inner,
                    per_op_us_median=med,
                    per_op_us_min=mn,
                    windows=nw,
                )
            except Exception as e:
                rec(
                    ev="floor_noop",
                    cores=ncores_x * ncores_y,
                    error=" | ".join(l.strip() for l in str(e).splitlines() if l.strip())[:300],
                )
rec(ev="done", terminated=stop)
ttnn.close_mesh_device(mesh)
