# DEVICE KERNEL DURATION of the ttnn ops that reach the comparison-to-zero compute APIs: median of 40 calls
# (4 reads of 10) per config. Run with TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1
# TT_METAL_PROFILER_CPP_POST_PROCESS=1.   kperf.py <out.json> [op:dtype,...]
import json
import os
import statistics
import sys

import torch
import ttnn

out_file = sys.argv[1]
DEFAULT = ("eqz:bfloat16,nez:bfloat16,gtz:bfloat16,gez:bfloat16,ltz:bfloat16,lez:bfloat16,"
           "eqz:int32,nez:int32,gtz:int32,gez:int32,ltz:int32,lez:int32,"
           "nez:float32,gez:float32,eqz:uint32,nez:uint16,"
           "logical_and:bfloat16,logical_or:bfloat16,logical_xor:bfloat16,"
           "logical_and:int32,logical_or:int32,logical_xor:int32")
combos = [c.split(":") for c in (sys.argv[2] if len(sys.argv) > 2 else DEFAULT).split(",")]
CALLS, READS, WARMUP = 10, 4, 2
KEY = "DEVICE KERNEL DURATION [ns]"
BINARY = {"logical_and", "logical_or", "logical_xor"}

SHARDED = [  # (H, W, strategy, grid y, grid x)
    (512, 512, "height", 2, 8), (512, 512, "width", 2, 8), (512, 512, "block", 8, 8),
    (1024, 1024, "height", 4, 8), (1024, 1024, "width", 4, 8), (1024, 1024, "block", 8, 8),
    (2048, 2048, "height", 8, 8), (2048, 2048, "width", 8, 8), (2048, 2048, "block", 8, 8),
]
INTERLEAVED = [(1, 1, 32, 32), (1, 1, 320, 384), (1, 3, 320, 384), (1, 1, 1024, 1024), (1, 1, 2048, 2048)]
if os.environ.get("DRY_SHORT") == "1":  # dry run: one sharded and one interleaved shape
    SHARDED, INTERLEAVED = SHARDED[:1], INTERLEAVED[1:2]
STRATEGY = {"height": ttnn.ShardStrategy.HEIGHT, "width": ttnn.ShardStrategy.WIDTH, "block": ttnn.ShardStrategy.BLOCK}


def host_tensor(shape, dtype_name, seed):
    g = torch.Generator().manual_seed(seed)
    if dtype_name in ("int32", "uint32", "uint16"):
        x = torch.randint(0 if dtype_name.startswith("u") else -1000, 1000, shape, dtype=torch.int32, generator=g)
    else:
        x = torch.randn(shape, generator=g)
    x.view(-1)[::3] = 0
    return x


def measure(device, fn):
    for _ in range(WARMUP):
        fn().deallocate()
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    ttnn.get_latest_programs_perf_data()
    durations = []
    for _ in range(READS):
        for _ in range(CALLS):
            fn().deallocate()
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
        tdtype = getattr(ttnn, dt)
        f = getattr(ttnn, op)
        configs = []
        for h, w, strat, gy, gx in SHARDED:
            shape = (1, 1, h, w)
            mc = ttnn.create_sharded_memory_config(shape, ttnn.CoreGrid(y=gy, x=gx), STRATEGY[strat], ttnn.ShardOrientation.ROW_MAJOR)
            configs.append((f"sharded|1x1x{h}x{w}|{strat}|{gy * gx}", shape, mc))
        for shape in INTERLEAVED:
            for mem_name, mc in (("dram", ttnn.DRAM_MEMORY_CONFIG), ("l1", ttnn.L1_MEMORY_CONFIG)):
                configs.append((f"interleaved|{'x'.join(map(str, shape))}|{mem_name}", shape, mc))
        for cname, shape, mc in configs:
            ta = ttnn.from_torch(host_tensor(shape, dt, 7), dtype=tdtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
            if op in BINARY:
                tb = ttnn.from_torch(host_tensor(shape, dt, 8), dtype=tdtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
                fn = lambda: f(ta, tb, memory_config=mc)
            else:
                tb = None
                fn = lambda: f(ta, memory_config=mc)
            d = measure(device, fn)
            name = f"{op}:{dt}|{cname}"
            results[name] = {"median": statistics.median(d), "all": d}
            print(f"{name}: {statistics.median(d):.0f}", flush=True)
            ta.deallocate()
            if tb is not None:
                tb.deallocate()
finally:
    ttnn.close_device(device)
json.dump(results, open(out_file, "w"), indent=1)
