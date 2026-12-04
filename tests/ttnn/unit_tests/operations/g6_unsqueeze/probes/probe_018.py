# Refinement 5 A/B: device kernel ns of g6_unsqueeze vs stock ttnn.unsqueeze, same input, one fresh run each.
import torch, ttnn, statistics
from ttnn.operations.g6_unsqueeze import g6_unsqueeze

dev = ttnn.open_device(device_id=0)
KEY = "DEVICE KERNEL DURATION [ns]"


def read_ns():
    ttnn.ReadDeviceProfiler(dev)
    tot = None
    for progs in (ttnn.get_latest_programs_perf_data() or {}).values():
        for p in progs:
            e = (getattr(p, "program_analyses_results", None) or {}).get(KEY)
            if e is not None:
                tot = (tot or 0) + float(e.duration)
    return tot


def meas(fn):
    fn()
    ttnn.synchronize_device(dev)
    read_ns()
    v = []
    for _ in range(3):
        fn()
        ttnn.synchronize_device(dev)
        v.append(read_ns())
    return statistics.median(v)


CASES = [
    ((1, 512), 2, ttnn.TILE_LAYOUT, ttnn.float32, "p1"),
    ((1, 256), 2, ttnn.TILE_LAYOUT, ttnn.float32, "p2"),
    ((57, 83), 1, ttnn.TILE_LAYOUT, ttnn.bfloat16, "rs57x83"),
    ((123, 259), -2, ttnn.TILE_LAYOUT, ttnn.bfloat16, "rs123x259"),
    ((8732,), 1, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, "sc8732"),
    ((2, 3, 64, 96), 2, ttnn.TILE_LAYOUT, ttnn.float32, "rs2x3x64x96f32"),
    ((64, 4096), 2, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, "sc64x4096"),
]
for shape, dim, layout, dtype, name in CASES:
    x = torch.randn(shape).to(torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32)
    t = ttnn.from_torch(x, dtype=dtype, layout=layout, device=dev)
    g = meas(lambda: g6_unsqueeze(t, dim))
    n = meas(lambda: ttnn.unsqueeze(t, dim))
    print(f"AB {name} g6={g} stock={n} ratio={g/n if g and n else None}")
ttnn.close_device(dev)
