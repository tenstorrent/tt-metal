# DEVICE KERNEL DURATION of the binary shifts: median of 40 calls (4 reads of 10) per config.
# Run with TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1.
# kperf.py <out.json> <op:dtype,...>
import json
import os
import statistics
import sys

import torch
import ttnn

out_file = sys.argv[1]
combos = [c.split(":") for c in sys.argv[2].split(",")]
CALLS, READS, WARMUP = 10, 4, 2
KEY = "DEVICE KERNEL DURATION [ns]"
OPS = {"lshift": ttnn.bitwise_left_shift, "rshift": ttnn.bitwise_right_shift, "lrshift": ttnn.logical_right_shift}

SHARDED = [  # (H, W, strategy, grid y, grid x)
    (512, 512, "height", 2, 8), (512, 512, "width", 2, 8), (512, 512, "block", 8, 8),
    (1024, 1024, "height", 4, 8), (1024, 1024, "width", 4, 8), (1024, 1024, "block", 8, 8),
    (2048, 2048, "height", 8, 8), (2048, 2048, "width", 8, 8), (2048, 2048, "block", 8, 8),
]
INTERLEAVED = [(1, 1, 32, 32), (1, 1, 320, 384), (1, 3, 320, 384), (1, 1, 1024, 1024), (1, 1, 2048, 2048)]
if os.environ.get("DRY_SHORT") == "1":  # dry run: one sharded and one interleaved shape
    SHARDED, INTERLEAVED = SHARDED[:1], INTERLEAVED[1:2]
STRATEGY = {"height": ttnn.ShardStrategy.HEIGHT, "width": ttnn.ShardStrategy.WIDTH, "block": ttnn.ShardStrategy.BLOCK}


def host_pair(shape, dtype_name):
    g = torch.Generator().manual_seed(7)
    hi = 2**16 if dtype_name == "uint16" else 2**31
    a = torch.randint(0, hi, shape, dtype=torch.int64, generator=g)
    b = torch.randint(0, 36, shape, dtype=torch.int64, generator=g)
    dt = torch.int64 if dtype_name == "uint32" else torch.int32
    return a.to(dt), b.to(dt)


def measure(device, fn, ta, tb):
    for _ in range(WARMUP):
        fn(ta, tb).deallocate()
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    ttnn.get_latest_programs_perf_data()
    durations = []
    for _ in range(READS):
        for _ in range(CALLS):
            fn(ta, tb).deallocate()
        ttnn.synchronize_device(device)
        ttnn.ReadDeviceProfiler(device)
        data = ttnn.get_latest_programs_perf_data()
        got = [p.program_analyses_results[KEY].duration for progs in data.values() for p in progs if KEY in p.program_analyses_results]
        assert len(got) == CALLS, f"expected {CALLS} programs, got {len(got)}"
        durations += got
    return durations


results = {}
device = ttnn.open_device(device_id=0)
try:
    for op, dt in combos:
        fn, tdtype = OPS[op], getattr(ttnn, dt)
        for h, w, strat, gy, gx in SHARDED:
            shape = (1, 1, h, w)
            mc = ttnn.create_sharded_memory_config(shape, ttnn.CoreGrid(y=gy, x=gx), STRATEGY[strat], ttnn.ShardOrientation.ROW_MAJOR)
            a, b = host_pair(shape, dt)
            ta = ttnn.from_torch(a, dtype=tdtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
            tb = ttnn.from_torch(b, dtype=tdtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
            d = measure(device, fn, ta, tb)
            name = f"{op}:{dt}|sharded|1x1x{h}x{w}|{strat}|{gy * gx}"
            results[name] = {"median": statistics.median(d), "all": d}
            print(f"{name}: {statistics.median(d):.0f}", flush=True)
            ta.deallocate(); tb.deallocate()
        for shape in INTERLEAVED:
            for mem_name, mc in (("dram", ttnn.DRAM_MEMORY_CONFIG), ("l1", ttnn.L1_MEMORY_CONFIG)):
                a, b = host_pair(shape, dt)
                ta = ttnn.from_torch(a, dtype=tdtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
                tb = ttnn.from_torch(b, dtype=tdtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
                d = measure(device, fn, ta, tb)
                name = f"{op}:{dt}|interleaved|{'x'.join(map(str, shape))}|{mem_name}"
                results[name] = {"median": statistics.median(d), "all": d}
                print(f"{name}: {statistics.median(d):.0f}", flush=True)
                ta.deallocate(); tb.deallocate()
finally:
    ttnn.close_device(device)
json.dump(results, open(out_file, "w"), indent=1)
