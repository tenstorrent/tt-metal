import ttnn

d = ttnn.open_device(device_id=0)
g = d.compute_with_storage_grid_size()
print("grid", g.x, g.y, "dram", d.dram_grid_size())
print("cols", [(d.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x) for x in range(g.x)])
print("rows", [(d.worker_core_from_logical_core(ttnn.CoreCoord(0, y)).y) for y in range(g.y)])
for b in range(d.dram_grid_size().x):
    c = d.dram_core_from_logical_core(ttnn.CoreCoord(b, 0))
    print("dram", b, c.x, c.y)
print([m for m in dir(d) if "dram" in m.lower() or "noc" in m.lower() or "bank" in m.lower()])
ttnn.close_device(d)
