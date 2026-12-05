import time, ttnn

device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
mcs = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 3))}),
        [32, 512],
        ttnn.ShardOrientation.ROW_MAJOR,
    ),
)


def tm(name, fn, n=3000):
    for _ in range(200):
        fn()
    best = 1e9
    for _ in range(7):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        best = min(best, (time.perf_counter() - t0) / n * 1e6)
    print(f"T {name}: {best:.3f} us")


bf, tl = ttnn.bfloat16, ttnn.TILE_LAYOUT
dealloc = ttnn.deallocate.function
raw = ttnn.allocate_tensor_on_device.function
for nm, shape, mc in [("c1", (1, 1, 1, 5120), ttnn.DRAM_MEMORY_CONFIG), ("c3", (1, 1, 32, 20480), mcs)]:
    spec = ttnn.TensorSpec(shape, bf, tl, mc)
    tm(nm + " TensorSpec build", lambda: ttnn.TensorSpec(shape, bf, tl, mc))
    tm(nm + " raw prebuilt spec", lambda: dealloc(raw(spec, device)))
    tm(nm + " raw 5arg", lambda: dealloc(raw(ttnn.Shape(shape), bf, tl, device, mc)))
    tm(nm + " dealloc-less raw 5arg (keep 1)", lambda: raw(ttnn.Shape(shape), bf, tl, device, mc))
ttnn.close_mesh_device(device)
