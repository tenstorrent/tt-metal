import ttnn

d = ttnn.open_device(device_id=0)
print("dram_grid", d.dram_grid_size(), "grid", d.compute_with_storage_grid_size())
ttnn.close_device(d)
