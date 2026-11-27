import ttnn

dev = ttnn.open_device(device_id=0)
g = dev.compute_with_storage_grid_size()
print("grid", g.x, g.y, "arch", dev.arch())
row = []
for y in range(g.y):
    print("y", y, [(lambda v: (v.x, v.y))(dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))) for x in range(g.x)])
for noc in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1):
    w = ttnn.get_optimal_dram_bank_to_logical_worker_assignment(dev, noc)
    print(noc, [(c.x, c.y) for c in w], [(lambda v: (v.x, v.y))(dev.worker_core_from_logical_core(c)) for c in w])
print(
    "dram banks",
    ttnn.get_memory_view(dev, ttnn.BufferType.DRAM).num_banks,
    "l1 banks",
    ttnn.get_memory_view(dev, ttnn.BufferType.L1).num_banks,
)
for attr in dir(dev):
    if "dram" in attr.lower() or "virtual" in attr.lower() or "bank" in attr.lower():
        print("attr", attr)
ttnn.close_device(dev)
