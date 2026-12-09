import time, sys, ttnn
from ttnn.operations.gen_empty import gen_empty

mod = sys.modules["ttnn.operations.gen_empty.gen_empty"]
device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
mc = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 3))}),
        [32, 512],
        ttnn.ShardOrientation.ROW_MAJOR,
    ),
)
shape = (1, 1, 32, 20480)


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
tm("validate", lambda: mod.validate(shape, dtype=bf, layout=tl, device=device, memory_config=mc))
tm("fast_out_scheme", lambda: mod._fast_out_scheme(shape, device, mc))
D = ttnn.DRAM_MEMORY_CONFIG
tm("mc==DRAM", lambda: mc == D)
tm("isinstance mc", lambda: isinstance(mc, ttnn.MemoryConfig))
tm("ml", lambda: mc.memory_layout)
tm("bt", lambda: mc.buffer_type)
tm("shard_spec", lambda: mc.shard_spec)
sp = mc.shard_spec
tm("sp.shape", lambda: sp.shape)
tm("sp.grid", lambda: sp.grid)
g = sp.grid
tm("num_cores", lambda: g.num_cores())
tm("is_sharded", lambda: mc.is_sharded())
dealloc = ttnn.deallocate
raw = ttnn.allocate_tensor_on_device.function
tm("raw alloc", lambda: dealloc(raw(ttnn.Shape(shape), bf, tl, device, mc)))
tm("wrapped alloc", lambda: dealloc(ttnn.allocate_tensor_on_device(ttnn.Shape(shape), bf, tl, device, mc)))
tm("g6", lambda: dealloc(gen_empty(shape, dtype=bf, layout=tl, device=device, memory_config=mc)))
tm("stock", lambda: dealloc(ttnn.empty(shape, dtype=bf, layout=tl, device=device, memory_config=mc)))
ttnn.close_mesh_device(device)
