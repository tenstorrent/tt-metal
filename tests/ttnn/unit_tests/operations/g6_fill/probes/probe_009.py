import sys, torch, ttnn

sys.path.insert(0, "tests/ttnn/unit_tests/operations/g6_fill")
from test_g6_fill_ab_stock import CASES
from ttnn.operations.g6_fill import g6_fill

device = ttnn.open_device(device_id=0)
REPS = 5


def times(fn):
    fn()
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    ttnn.get_latest_programs_perf_data()
    for _ in range(REPS):
        fn()
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    data = ttnn.get_latest_programs_perf_data()
    ds = []
    for progs in data.values():
        for p in progs:
            r = p.program_analyses_results.get("DEVICE KERNEL DURATION [ns]")
            if r is not None:
                ds.append(r.duration)
    ds.sort()
    return ds[len(ds) // 2] if ds else None, len(ds)


try:
    for shape, dtype, layout, value, use_out in CASES:
        td = torch.int32 if dtype == ttnn.int32 else torch.float32
        x = ttnn.from_torch(torch.zeros(shape, dtype=td), dtype=dtype, layout=layout, device=device)
        out = ttnn.from_torch(torch.zeros(shape, dtype=td), dtype=dtype, layout=layout, device=device)
        kw = {"output_tensor": out} if use_out else {}
        g, ng = times(lambda: g6_fill(x, value, **kw))
        s, ns = times(lambda: ttnn.fill(x, value, **kw))
        print(
            f"AB {dtype} {shape} {layout} out={use_out}: g6 {g} ns (n={ng})  stock {s} ns (n={ns})  ratio {g/s if g and s else None:.3f}"
        )
finally:
    ttnn.close_device(device)
