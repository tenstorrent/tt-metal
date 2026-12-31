# DEVICE KERNEL DURATION of ttnn.moe (its compute kernel calls eqz_tile): median of 40 calls per shape, as fperf.py.
# moeperf.py <out.json>
import json
import os
import statistics
import sys

import torch
import ttnn

CALLS, READS, WARMUP = 10, 4, 2
KEY = "DEVICE KERNEL DURATION [ns]"
SHAPES = [(1, 1, 32, 64), (1, 1, 32, 256), (1, 1, 32, 1024), (1, 1, 128, 256)]  # N, C, H, W
if os.environ.get("DRY_SHORT") == "1":  # dry run: one shape
    SHAPES = SHAPES[:1]
k, E, e = 32, 8, 2

results = {}
device = ttnn.open_device(device_id=0)
try:
    for N, C, H, W in SHAPES:
        name = f"moe:bfloat16|{N}x{C}x{H}x{W}"
        try:
            g = torch.Generator().manual_seed(2005)
            x = torch.randn([N, C, H, W], generator=g).to(torch.bfloat16)
            x[:, :, :, E:] = 0
            em = torch.zeros([N, C, 1, W], dtype=torch.bfloat16)
            em[:, :, :, E:] = float("-inf")
            tm = torch.zeros([N, C, 1, k], dtype=torch.bfloat16)
            tm[:, :, :, e:] = float("-inf")
            tx, tem, ttm = (ttnn.from_torch(t, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device) for t in (x, em, tm))
            fn = lambda: ttnn.moe(tx, tem, ttm, k)
            for _ in range(WARMUP):
                fn().deallocate()
            ttnn.synchronize_device(device)
            ttnn.ReadDeviceProfiler(device)
            ttnn.get_latest_programs_perf_data()
            d = []
            for _ in range(READS):
                for _ in range(CALLS):
                    fn().deallocate()
                ttnn.synchronize_device(device)
                ttnn.ReadDeviceProfiler(device)
                data = ttnn.get_latest_programs_perf_data()
                got = [p.program_analyses_results[KEY].duration for progs in data.values() for p in progs if KEY in p.program_analyses_results]
                assert len(got) == CALLS, f"expected {CALLS} programs, got {len(got)}"
                d += got
        except Exception as ex:  # noqa: BLE001
            print(f"{name}: REJECTED {str(ex).splitlines()[0][:200]}", flush=True)
            results[name] = {"rejected": str(ex).splitlines()[0][:300]}
            continue
        results[name] = {"median": statistics.median(d), "all": d}
        print(f"{name}: {statistics.median(d):.0f}", flush=True)
finally:
    ttnn.close_device(device)
json.dump(results, open(sys.argv[1], "w"), indent=1)
