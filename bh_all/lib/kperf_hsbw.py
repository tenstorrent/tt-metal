# Kernel time of ttnn.hardsigmoid_bw's fused program (adapted from kperf_sign.py): median of 40 calls (4 reads of 10)
# per config, measured with kspan.durations. grad and input share one memory config, so every call runs the program
# that calls hardsigmoid_bw_tile. bfloat16 only: the program runs for bfloat16 tiles alone.
# Run with TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1, and kspan.py
# (bh_all/lib) on sys.path.
#   kperf_hsbw.py <out.json> [dtypes, default bfloat16]   (#72131 port agent's kperf_hardsigmoid_bw.py)
import json
import os
import statistics
import sys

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
    g = torch.Generator().manual_seed(7)
    x = torch.rand(shape, generator=g) * 8 - 4  # about three quarters of x inside (-3, 3)
    x.view(-1)[::3] = 0
    grad = torch.randn(shape, generator=g)
    return x, grad


def call(tg, tx):
    for t in ttnn.hardsigmoid_bw(tg, tx):
        t.deallocate()


def measure(device, tg, tx):
    for _ in range(WARMUP):
        call(tg, tx)
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    ttnn.get_latest_programs_perf_data()
    durations = []
    for _ in range(READS):
        for _ in range(CALLS):
            call(tg, tx)
        ttnn.synchronize_device(device)
        ttnn.ReadDeviceProfiler(device)
        data = ttnn.get_latest_programs_perf_data()
        got = kspan.durations(data, KEY)
        # One program per call: the fused one, not the composite's several.
        assert len(got) == CALLS, f"expected {CALLS} programs, got {len(got)}"
        durations += got
    return durations


def to_device(host, dtype, device, mc):
    return ttnn.from_torch(host, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)


results = {}
device = ttnn.open_device(device_id=0)
try:
    for dt in dtypes:
        tdtype = getattr(ttnn, dt)
        for h, w, strat, gy, gx in SHARDED:
            shape = (1, 1, h, w)
            mc = ttnn.create_sharded_memory_config(shape, ttnn.CoreGrid(y=gy, x=gx), STRATEGY[strat], ttnn.ShardOrientation.ROW_MAJOR)
            x, grad = host_tensors(shape)
            tx, tg = to_device(x, tdtype, device, mc), to_device(grad, tdtype, device, mc)
            d = measure(device, tg, tx)
            name = f"{dt}|sharded|1x1x{h}x{w}|{strat}|{gy * gx}"
            results[name] = {"median": statistics.median(d), "all": d}
            print(f"{name}: {statistics.median(d):.0f}", flush=True)
            tx.deallocate()
            tg.deallocate()
        for shape in INTERLEAVED:
            for mem_name, mc in (("dram", ttnn.DRAM_MEMORY_CONFIG), ("l1", ttnn.L1_MEMORY_CONFIG)):
                x, grad = host_tensors(shape)
                tx, tg = to_device(x, tdtype, device, mc), to_device(grad, tdtype, device, mc)
                d = measure(device, tg, tx)
                name = f"{dt}|interleaved|{'x'.join(map(str, shape))}|{mem_name}"
                results[name] = {"median": statistics.median(d), "all": d}
                print(f"{name}: {statistics.median(d):.0f}", flush=True)
                tx.deallocate()
                tg.deallocate()
finally:
    ttnn.close_device(device)
json.dump(results, open(out_file, "w"), indent=1)
