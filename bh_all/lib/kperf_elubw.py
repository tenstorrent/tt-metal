# Kernel time of ttnn.elu_bw and ttnn.celu_bw at alpha = 1.0 (#72130; the port agent's kperf_elu_bw.py): the calls
# that run elu_bw_tile, one fused program each,
# adapted from kperf_sign.py: median of 40 calls (4 reads of 10) per config, each call's time from kspan.durations.
#   kperf_elubw.py <out.json> [ops, default elu_bw,celu_bw]
# Run with TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 and
# TT_METAL_PROFILER_DIR set. Only bfloat16 tiles reach the kernel (bfloat8_b and other alphas run the composite).
import json
import os
import statistics
import sys

import torch
import ttnn

import kspan  # kernel time per core timer group, from the raw device log (lib/kspan.py, next to this script)

out_file = sys.argv[1]
ops = sys.argv[2].split(",") if len(sys.argv) > 2 else ["elu_bw", "celu_bw"]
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
OPS = {
    "elu_bw": lambda g, x: ttnn.elu_bw(g, x, alpha=1.0)[0],
    "celu_bw": lambda g, x: ttnn.celu_bw(g, x, alpha=1.0)[0],
}


def host_tensors(shape):
    """x on both sides of 0 and down past the exp clamp; grad of either sign."""
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(shape, generator=gen) * 4
    x.view(-1)[::7] = -150.0
    grad = torch.randn(shape, generator=gen)
    return x.to(torch.bfloat16), grad.to(torch.bfloat16)


def measure(device, call, g, x):
    for _ in range(WARMUP):
        call(g, x).deallocate()
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    ttnn.get_latest_programs_perf_data()
    durations = []
    for _ in range(READS):
        for _ in range(CALLS):
            call(g, x).deallocate()
        ttnn.synchronize_device(device)
        ttnn.ReadDeviceProfiler(device)
        data = ttnn.get_latest_programs_perf_data()
        got = kspan.durations(data, KEY)
        assert len(got) == CALLS, f"expected {CALLS} programs (one fused program per call), got {len(got)}"
        durations += got
    return durations


def run(device, results, name, mc, shape):
    xh, gh = host_tensors(shape)
    x = ttnn.from_torch(xh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    g = ttnn.from_torch(gh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
    for op in ops:
        d = measure(device, OPS[op], g, x)
        key = f"{op}:bfloat16|{name}"
        results[key] = {"median": statistics.median(d), "all": d}
        print(f"{key}: {statistics.median(d):.0f}", flush=True)
    x.deallocate()
    g.deallocate()


results = {}
device = ttnn.open_device(device_id=0)
try:
    for h, w, strat, gy, gx in SHARDED:
        shape = (1, 1, h, w)
        mc = ttnn.create_sharded_memory_config(shape, ttnn.CoreGrid(y=gy, x=gx), STRATEGY[strat], ttnn.ShardOrientation.ROW_MAJOR)
        run(device, results, f"sharded|1x1x{h}x{w}|{strat}|{gy * gx}", mc, shape)
    for shape in INTERLEAVED:
        for mem_name, mc in (("dram", ttnn.DRAM_MEMORY_CONFIG), ("l1", ttnn.L1_MEMORY_CONFIG)):
            run(device, results, f"interleaved|{'x'.join(map(str, shape))}|{mem_name}", mc, shape)
finally:
    ttnn.close_device(device)
json.dump(results, open(out_file, "w"), indent=1)
