import ttnn

dev = ttnn.open_device(device_id=0)
g = dev.compute_with_storage_grid_size()
print("grid", g.x, g.y)
xs = [dev.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)).x for x in range(g.x)]
ys = [dev.worker_core_from_logical_core(ttnn.CoreCoord(0, y)).y for y in range(g.y)]
print("worker virt x", xs)
print("worker virt y", ys)
dg = dev.dram_grid_size()
print("dram grid", dg.x, dg.y)
for x in range(dg.x):
    for y in range(dg.y):
        c = dev.dram_core_from_logical_core(ttnn.CoreCoord(x, y))
        print("dram", x, y, "->", c.x, c.y)
try:
    print("opt", [(c.x, c.y) for c in dev.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0)])
except Exception as e:
    print("opt err", e)
ttnn.close_device(dev)
