import time, sys, ttnn
from ttnn.operations.gen_empty import gen_empty

mod = sys.modules["ttnn.operations.gen_empty.gen_empty"]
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
dealloc = ttnn.deallocate
raw = ttnn.allocate_tensor_on_device.function
for nm, shape, mc in [("c1", (1, 1, 1, 5120), ttnn.DRAM_MEMORY_CONFIG), ("c3", (1, 1, 32, 20480), mcs)]:
    spec = mod._tensor_spec(shape, bf, tl, mc)
    tm(nm + " validate", lambda: mod.validate(shape, dtype=bf, layout=tl, device=device, memory_config=mc))
    tm(nm + " _tensor_spec", lambda: mod._tensor_spec(shape, bf, tl, mc))
    tm(nm + " hash key", lambda: hash((shape, bf, tl, mc)))
    tm(nm + " hash bf", lambda: hash(bf))
    tm(nm + " raw spec alloc", lambda: dealloc(raw(spec, device)))
    tm(nm + " raw 5arg", lambda: dealloc(raw(ttnn.Shape(shape), bf, tl, device, mc)))
    tm(nm + " g6", lambda: dealloc(gen_empty(shape, dtype=bf, layout=tl, device=device, memory_config=mc)))
    tm(nm + " stock", lambda: dealloc(ttnn.empty(shape, dtype=bf, layout=tl, device=device, memory_config=mc)))
print("T memo size", len(mod._SPEC_MEMO))
ttnn.close_mesh_device(device)
