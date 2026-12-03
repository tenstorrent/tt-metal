import torch, ttnn
from ttnn.operations.g6_expand import g6_expand, last_plan

dev = ttnn.open_device(device_id=0)


def dur(fn):
    for _ in range(2):
        fn()
    ttnn.synchronize_device(dev)
    ttnn.ReadDeviceProfiler(dev)
    ttnn.get_latest_programs_perf_data()
    fn()
    ttnn.synchronize_device(dev)
    ttnn.ReadDeviceProfiler(dev)
    d = ttnn.get_latest_programs_perf_data()
    vals = []
    for k, progs in d.items():
        for p in progs:
            r = p.program_analyses_results.get("DEVICE KERNEL DURATION [ns]")
            if r is not None:
                vals.append(r.duration)
    return vals


cases = [((1, 1, 1, w), [1, 1, w, w], ttnn.bfloat16, ttnn.TILE_LAYOUT) for w in (512, 256, 196, 185, 207)]
cases += [
    ((32, 1), [32, 32], None, ttnn.TILE_LAYOUT),
    ((32, 1), [32, 32], None, ttnn.ROW_MAJOR_LAYOUT),
    ((1, 1, 1, 96), [2, 3, 70, 96], None, ttnn.TILE_LAYOUT),
    ((2, 70, 1), [2, 70, 65], None, ttnn.ROW_MAJOR_LAYOUT),
    ((1, 1, 1, 256), [4, 1, 256, 256], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 1, 1, 512), [1, 1, 512, 512], None, ttnn.TILE_LAYOUT),
]
for shp, sizes, dt, lay in cases:
    t = torch.randn(shp)
    x = ttnn.from_torch(t.to(torch.bfloat16) if dt else t, dtype=dt, layout=lay, device=dev)
    g = dur(lambda: g6_expand(x, sizes))
    reg = last_plan.get("regime")
    s = dur(lambda: ttnn.expand(x, sizes))
    print("P", shp, sizes, x.dtype, lay, reg, "g6", g, "stock", s)
ttnn.close_device(dev)
