# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B1-PEAKS (a): stock-op sweep on ONE chip: ttnn.matmul M=32 over a K x N sweep, bf16/bfp8/bfp4 weights, interleaved and
DRAM-sharded (decode_matmul.py configs, 1 reader, and the multi-core pipeline with 2/3 readers per bank), trace replay.
One JSON line per config (median / min over windows of 5 replays x 20 ops). Run via chips.sh (one chip)."""
import argparse
import importlib.util
import json
import math
import os
import signal
import sys
import time

import torch

import ttnn

DM = "/home/ttuser/ssinghal/main/tt-metal/models/demos/blackhole/qwen38_flash_next/ttnn/decode_matmul.py"
spec = importlib.util.spec_from_file_location("decode_matmul", DM)
dm = importlib.util.module_from_spec(spec)
sys.modules["decode_matmul"] = dm
spec.loader.exec_module(dm)

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--secs", type=float, default=1.5)
ap.add_argument("--shapes", default="")  # "KxN,KxN"
ap.add_argument("--dtypes", default="bf16,bf8,bf4")
ap.add_argument(
    "--variants", default="inter,sh1_8_4,sh1_16,pipe2_8,pipe2_16,pipe3_8,pipe3_16,pipe3_32"
)  # <kind>_<activation/output L1 cores>[_<in0_block_w>]
ap.add_argument("--prof", action="store_true")  # also device-profiler kernel durations (untraced)
ap.add_argument("--noacc", action="store_true")  # fp32_dest_acc_en off
ap.add_argument("--fid", default="")  # override fidelity name for all dtypes
a = ap.parse_args()
SHAPES = [
    (2048, 512),
    (2048, 1024),
    (2048, 2048),
    (2048, 4096),
    (2048, 8192),
    (2048, 16384),
    (2048, 32768),
    (2048, 62080),
    (512, 2048),
    (1024, 2048),
    (4096, 2048),
    (8192, 2048),
    (4096, 8192),
]
if a.shapes:
    SHAPES = [tuple(int(v) for v in s.split("x")) for s in a.shapes.split(",")]
DT = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}
stop = False
signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__("stop", True))
fo = open(a.out, "a")


def rec(**k):
    s = json.dumps(k)
    print(s, flush=True)
    fo.write(s + "\n")
    fo.flush()


mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20)
rec(
    ev="open",
    visible=os.environ.get("TT_VISIBLE_DEVICES"),
    banks=dm._dram_bank_count(mesh),
    grid=str(mesh.compute_with_storage_grid_size()),
    dram_grid=str(mesh.dram_grid_size()),
)


def kernel_ns(fn, mesh, n=3):
    """DEVICE KERNEL / FW duration (ns) of the op via the device profiler (needs TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1
    TT_METAL_PROFILER_CPP_POST_PROCESS=1): n untraced calls, each followed by ReadDeviceProfiler; the last program of each read.
    """
    out = {"KERNEL": [], "FW": []}
    for _ in range(n):
        o = fn()
        ttnn.synchronize_device(mesh)
        ttnn.ReadDeviceProfiler(mesh)
        if o is not None:
            try:
                ttnn.deallocate(o)
            except Exception:
                pass
        for dev, ps in (ttnn.get_latest_programs_perf_data() or {}).items():
            if ps:
                for k in out:
                    r = ps[-1].program_analyses_results.get(f"DEVICE {k} DURATION [ns]")
                    if r is not None and r.duration is not None:
                        out[k].append(r.duration)
    return {f"{k.lower()}_ns_median": sorted(v)[len(v) // 2] for k, v in out.items() if v} | {
        f"{k.lower()}_ns_min": min(v) for k, v in out.items() if v
    }


def trace_time(fn, secs):
    t0 = time.perf_counter()
    fn()
    ttnn.synchronize_device(mesh)
    first_ms = (time.perf_counter() - t0) * 1e3
    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(20):
        ttnn.deallocate(fn())
    ttnn.end_trace_capture(mesh, tid, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
    wins = []
    t_end = time.time() + secs
    while (time.time() < t_end or len(wins) < 8) and not stop:
        t0 = time.perf_counter()
        for _ in range(5):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        wins.append((time.perf_counter() - t0) / 100 * 1e6)
    ttnn.release_trace(mesh, tid)
    wins.sort()
    return dict(
        median_us=round(wins[len(wins) // 2], 2),
        min_us=round(wins[0], 2),
        max_us=round(wins[-1], 2),
        windows=len(wins),
        first_ms=round(first_ms, 1),
    )


def ckc(dtype):
    fid = a.fid or dm.dense_math_fidelity_name(dtype)
    return fid, ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=getattr(ttnn.MathFidelity, fid),
        math_approx_mode=False,
        fp32_dest_acc_en=not a.noacc,
        packer_l1_acc=False,
    )


for K, N in SHAPES:
    wt = torch.randn(1, 1, K, N)
    xt = torch.randn(1, 1, 32, K)
    for dn in a.dtypes.split(","):
        dtype = DT[dn]
        fid, cfg = ckc(dtype)
        nominal = math.ceil(K / 32) * math.ceil(N / 32) * dm.DENSE_TILE_BYTES[dtype]
        x = ttnn.from_torch(
            xt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        for var in a.variants.split(","):
            if stop:
                break
            base = dict(ev="cfg", K=K, N=N, dtype=dn, fid=fid, variant=var, nominal_bytes=nominal)
            w = None
            try:
                if var == "inter":
                    w = ttnn.from_torch(
                        wt, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
                    )
                    fn = lambda: ttnn.matmul(x, w, memory_config=ttnn.DRAM_MEMORY_CONFIG, compute_kernel_config=cfg)
                    moved = nominal
                else:
                    kind, nc, *bw = var.split("_")
                    nc = int(nc)
                    w = ttnn.from_torch(
                        wt,
                        dtype=dtype,
                        layout=ttnn.TILE_LAYOUT,
                        device=mesh,
                        memory_config=dm.dram_sharded_weight_memory_config(mesh, K, N),
                    )
                    act_mc, pc = dm.dram_sharded_matmul_configs(mesh, K, N, num_cores=nc)
                    if kind.startswith("pipe"):
                        pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
                            in0_block_w=int(bw[0]) if bw else pc.in0_block_w,
                            per_core_M=1,
                            per_core_N=pc.per_core_N,
                            fused_activation=None,
                            num_workers_per_dram_bank=int(kind[4:]),
                            use_multicore_pipeline=True,
                        )
                    if bw and kind == "sh1":
                        pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
                            in0_block_w=int(bw[0]), per_core_M=1, per_core_N=pc.per_core_N, fused_activation=None
                        )
                    xs = ttnn.to_memory_config(x, act_mc)
                    fn = lambda: ttnn.linear(
                        xs,
                        w,
                        program_config=pc,
                        memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                        compute_kernel_config=cfg,
                    )
                    moved = dm.bank_tiles(mesh, K, N) * 8 * dm.DENSE_TILE_BYTES[dtype] * math.ceil(K / 32)
                    base["nc"] = nc
                r = trace_time(fn, a.secs)
                if a.prof:
                    r.update(kernel_ns(fn, mesh))
                r["GBps_nominal_median"] = round(nominal / r["median_us"] / 1e3, 1)
                r["GBps_nominal_min"] = round(nominal / r["min_us"] / 1e3, 1)
                r["GBps_padded_median"] = round(moved / r["median_us"] / 1e3, 1)
                rec(**base, **r)
            except Exception as e:  # config not supported: record and go on (host-side TT_FATAL)
                rec(
                    **base,
                    error=" | ".join(
                        l.strip() for l in str(e).splitlines() if l.strip() and not l.lstrip().startswith("---")
                    )[:500],
                )
            if w is not None:
                ttnn.deallocate(w)
        ttnn.deallocate(x)
    if stop:
        break
rec(ev="done", terminated=stop)
ttnn.close_mesh_device(mesh)
