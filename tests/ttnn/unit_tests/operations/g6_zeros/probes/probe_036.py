import ttnn, torch

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
print(
    "P L1 banks",
    ttnn.get_memory_view(dev, ttnn.BufferType.L1).num_banks,
    "grid",
    dev.compute_with_storage_grid_size(),
    "DRAM",
    ttnn.get_memory_view(dev, ttnn.BufferType.DRAM).num_banks,
)
for shape, dt in [
    ((1, 1, 480, 128), ttnn.bfloat16),
    ((1, 1, 512, 128), ttnn.bfloat16),
    ((1, 1, 224, 128), ttnn.float32),
    ((1, 1, 256, 128), ttnn.float32),
    ((32, 32), ttnn.bfloat8_b),
    ((), ttnn.bfloat8_b),
]:
    dev.clear_program_cache()
    t = ttnn.zeros(list(shape), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    print("P L1", shape, dt, dev.num_program_cache_entries())
for dt in [ttnn.bfloat8_b, ttnn.bfloat4_b]:
    try:
        ttnn.zeros([32, 32], dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        print("P RM ok", dt)
    except Exception as e:
        print("P RM", dt, type(e).__name__, str(e)[:120])
try:
    ttnn.zeros([2, -1], dtype=ttnn.bfloat16, device=dev)
    print("P neg ok")
except Exception as e:
    print("P neg", type(e).__name__, str(e)[:120])
t = ttnn.allocate_tensor_on_device(ttnn.Shape([]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
print("P rank0 alloc", t.buffer_num_pages(), t.padded_shape)
s = ttnn.Shape([1, 1, 8192, 3072])
print("P Shape iter", list(s), [type(x) for x in s][:1])
h = ttnn.zeros([2, 3], ttnn.bfloat16)
print("P host topo", h.tensor_topology(), h.storage_type())
ttnn.close_mesh_device(dev)
