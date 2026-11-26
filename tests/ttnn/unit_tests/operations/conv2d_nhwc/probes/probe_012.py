import ttnn

dev = ttnn.open_device(device_id=0)
g = dev.compute_with_storage_grid_size()
print("GRID", g.x, g.y, "L1", ttnn.get_max_worker_l1_unreserved_size(), "dram", dev.dram_grid_size())
ttnn.close_device(dev)
