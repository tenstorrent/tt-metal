import time, ttnn
from ttnn.operations.g6_zeros import g6_zeros

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
dev.enable_program_cache()
T = ttnn.TILE_LAYOUT
D = ttnn.DRAM_MEMORY_CONFIG
L = ttnn.L1_MEMORY_CONFIG
forms = [
    ((32831, 1, 32, 256), ttnn.bfloat8_b, D, 5),
    ((16, 12, 128, 128), ttnn.float32, D, 50),
    ((8, 12, 128, 128), ttnn.float32, D, 50),
    ((1, 4, 256, 128), ttnn.bfloat16, None, 200),
    ((1, 2, 3, 4, 5, 6, 7, 8, 9), ttnn.bfloat16, D, 100),
    ((1, 1, 8192, 3072), ttnn.bfloat16, D, 50),
    ((1, 1, 512, 128), ttnn.bfloat16, L, 200),
    ((1, 1, 2048, 1024), ttnn.bfloat16, L, 100),
    ((2, 64, 64), ttnn.bfloat8_b, L, 200),
]
for shape, dt, mc, n in forms:
    kw = dict(dtype=dt, layout=T, device=dev)
    if mc is not None:
        kw["memory_config"] = mc
    res = {}
    for rep in range(2):
        for name, fn in (("stock", ttnn.zeros), ("ours", g6_zeros)):
            out = fn(list(shape), **kw)
            ttnn.synchronize_device(dev)
            ttnn.deallocate(out)
            t0 = time.perf_counter()
            for _ in range(n):
                out = fn(list(shape), **kw)
                ttnn.deallocate(out)
            ttnn.synchronize_device(dev)
            res[name] = (time.perf_counter() - t0) / n * 1e6
    o = g6_zeros(list(shape), **kw)
    ok = bool((ttnn.to_torch(o).float() == 0).all())
    print(
        "P %-28s %-9s %-4s stock %8.1f us  ours %8.1f us %s"
        % (shape, str(dt).split(".")[-1], "L1" if mc is L else "DRAM", res["stock"], res["ours"], "ok" if ok else "BAD")
    )
ttnn.close_mesh_device(dev)
