import ttnn

d = ttnn.open_device(device_id=0)
mv = ttnn.get_memory_view(d, ttnn.BufferType.L1)
g = d.compute_with_storage_grid_size()
print("RES banks", mv.num_banks, "grid", g.x, g.y)
print(
    "RES",
    [(x, d.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x) for x in range(g.x)],
    [d.worker_core_from_logical_core(ttnn.CoreCoord(0, y)).y for y in range(g.y)],
)
ttnn.close_device(d)
