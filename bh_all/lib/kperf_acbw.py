# Kernel time of ttnn.acos_bw (adapted from kperf_sign.py): median of 40 calls (4 reads of 10) per config, each call's
# time taken by kspan.durations. bfloat16 only: the op runs acos_bw_tile for bfloat16 tiles alone (bfloat8_b, float32
# and mixed operands take the composite).
# Run with TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 and
# TT_METAL_PROFILER_DIR set. kspan.py is imported from KSPAN_DIR, else from this script's directory.
#   kperf_acbw.py <out.json> [bfloat16]   (#72142; the port agent's kperf_acos_bw.py)
import json
import os
import statistics
import sys

sys.path.insert(0, os.environ.get("KSPAN_DIR", os.path.dirname(os.path.abspath(__file__))))

import torch
import ttnn

import kspan  # kernel time per core timer group, from the raw device log

out_file = sys.argv[1]
dtypes = sys.argv[2].split(",") if len(sys.argv) > 2 else ["bfloat16"]
CALLS, READS, WARMUP = 10, 4, 2
KEY = "DEVICE KERNEL DURATION [ns]"

SHARDED = [  # (H, W, strategy, grid y, grid x)
    (512, 512, "height", 2, 8), (512, 512, "width", 2, 8), (512, 512, "block", 8, 8),
    (1024, 1024, "height", 4, 8), (1024, 1024, "width", 4, 8), (1024, 1024, "block", 8, 8),
    (2048, 2048, "height", 8, 8), (2048, 2048, "width", 8, 8), (2048, 2048, "block", 8, 8),
]
INTERLEAVED = [(1, 1, 32, 32), (1, 1, 320, 384), (1, 3, 320, 384), (1, 1, 1024, 1024), (1, 1, 2048, 2048)]
if os.environ.get("DRY_SHORT") == "1":  # dry run: one sharded and one interleaved shape
    SHARDED, INTERLEAVED = SHARDED[:1], INTERLEAVED[1:2]
STRATEGY = {"height": ttnn.ShardStrategy.HEIGHT, "width": ttnn.ShardStrategy.WIDTH, "block": ttnn.ShardStrategy.BLOCK}


def host_tensors(shape):
    """x over (-1, 1), where the result is finite, and a random grad."""
    g = torch.Generator().manual_seed(7)
    x = torch.rand(shape, generator=g) * 1.98 - 0.99
    grad = torch.randn(shape, generator=g)
    return x, grad


def measure(device, tgrad, tin):
    for _ in range(WARMUP):
        ttnn.acos_bw(tgrad, tin)[0].deallocate()
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    ttnn.get_latest_programs_perf_data()
    durations = []
    for _ in range(READS):
        for _ in range(CALLS):
            ttnn.acos_bw(tgrad, tin)[0].deallocate()
        ttnn.synchronize_device(device)
        ttnn.ReadDeviceProfiler(device)
        data = ttnn.get_latest_programs_perf_data()
        got = kspan.durations(data, KEY)
        assert len(got) == CALLS, f"expected {CALLS} programs, got {len(got)}"
        durations += got
    return durations


def run_config(device, name, shape, tdtype, mc, results):
    x, grad = host_tensors(shape)
    tin = ttnn.from_torch(x, dtype=tdtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    tgrad = ttnn.from_torch(grad, dtype=tdtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    d = measure(device, tgrad, tin)
    results[name] = {"median": statistics.median(d), "all": d}
    print(f"{name}: {statistics.median(d):.0f}", flush=True)
    tin.deallocate()
    tgrad.deallocate()


results = {}
device = ttnn.open_device(device_id=0)
try:
    for dt in dtypes:
        tdtype = getattr(ttnn, dt)
        for h, w, strat, gy, gx in SHARDED:
            shape = (1, 1, h, w)
            mc = ttnn.create_sharded_memory_config(shape, ttnn.CoreGrid(y=gy, x=gx), STRATEGY[strat], ttnn.ShardOrientation.ROW_MAJOR)
            run_config(device, f"{dt}|sharded|1x1x{h}x{w}|{strat}|{gy * gx}", shape, tdtype, mc, results)
        for shape in INTERLEAVED:
            for mem_name, mc in (("dram", ttnn.DRAM_MEMORY_CONFIG), ("l1", ttnn.L1_MEMORY_CONFIG)):
                run_config(device, f"{dt}|interleaved|{'x'.join(map(str, shape))}|{mem_name}", shape, tdtype, mc, results)
finally:
    ttnn.close_device(device)
json.dump(results, open(out_file, "w"), indent=1)
