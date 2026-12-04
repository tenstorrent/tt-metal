import ttnn
from ttnn.operations.g6_zeros import g6_zeros

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
T = ttnn.TILE_LAYOUT
D = ttnn.DRAM_MEMORY_CONFIG
L = ttnn.L1_MEMORY_CONFIG
forms = [
    ((32831, 1, 32, 256), ttnn.bfloat8_b, D),
    ((16, 12, 128, 128), ttnn.float32, D),
    ((8, 12, 128, 128), ttnn.float32, D),
    ((1, 4, 256, 128), ttnn.bfloat16, None),
    ((1, 2, 3, 4, 5, 6, 7, 8, 9), ttnn.bfloat16, D),
    ((1, 1, 8192, 3072), ttnn.bfloat16, D),
    ((1, 1, 512, 128), ttnn.bfloat16, L),
    ((1, 1, 2048, 1024), ttnn.bfloat16, L),
    ((2, 64, 64), ttnn.bfloat8_b, L),
]


def dur(fn, shape, dt, mc):
    kw = dict(dtype=dt, layout=T, device=dev)
    if mc is not None:
        kw["memory_config"] = mc
    for _ in range(2):  # 2nd run: cached program
        out = fn(list(shape), **kw)
        ttnn.synchronize_device(dev)
        ttnn.deallocate(out)
        ttnn.ReadDeviceProfiler(dev)
    data = ttnn.get_latest_programs_perf_data()
    res = []
    for d, progs in data.items():
        for p in progs:
            res.append(p)
    return res


for shape, dt, mc in forms:
    for name, fn in (("stock", ttnn.zeros), ("ours", g6_zeros)):
        r = dur(fn, shape, dt, mc)
        s = []
        for p in r:
            ka = p.program_analyses_results
            v = ka.get("DEVICE KERNEL DURATION [ns]") if hasattr(ka, "get") else None
            s.append(v.duration if v is not None else None)
        print("P", shape, dt, "L1" if mc is L else "DRAM", name, s)
ttnn.close_mesh_device(dev)
