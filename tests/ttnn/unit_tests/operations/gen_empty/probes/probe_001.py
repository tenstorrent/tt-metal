import time, ttnn
import sys, ttnn.operations.gen_empty

m = sys.modules["ttnn.operations.gen_empty.gen_empty"]
dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
ws = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 3))}),
        [32, 512],
        ttnn.ShardOrientation.ROW_MAJOR,
    ),
)
m.SUPPORTED["out_scheme"].append("width_sharded")
o = m.gen_empty((1, 1, 32, 20480), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ws)
print("RES c3", o.shape, o.memory_config(), dev.num_program_cache_entries())
ttnn.deallocate(o)
D = ttnn.DRAM_MEMORY_CONFIG


def bench(name, fn, n=2000):
    for _ in range(100):
        ttnn.deallocate(fn())
    best = []
    for r in range(5):
        t = time.perf_counter()
        for _ in range(n):
            ttnn.deallocate(fn())
        best.append((time.perf_counter() - t) / n * 1e6)
    print(f"RES {name}: min {min(best):.2f} us/call  med {sorted(best)[2]:.2f}")


for shp, mc, tag in [((1, 1, 1, 5120), D, "c1"), ((1, 16, 1, 5120), D, "c8"), ((1, 1, 32, 20480), ws, "c3")]:
    bench(
        f"{tag} gen_empty",
        lambda: m.gen_empty(shp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc),
    )
    bench(
        f"{tag} bare alloc",
        lambda: ttnn.allocate_tensor_on_device(ttnn.Shape(list(shp)), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc),
    )
    bench(
        f"{tag} ttnn.empty",
        lambda: ttnn.empty(shp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc),
    )
    bench(
        f"{tag} validate only",
        lambda: (
            m.validate(shp, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc),
            ttnn.allocate_tensor_on_device(ttnn.Shape(list(shp)), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc),
        )[1],
    )
print("RES progs", dev.num_program_cache_entries())
ttnn.close_mesh_device(dev)
