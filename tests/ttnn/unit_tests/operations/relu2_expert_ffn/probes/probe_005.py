import ttnn
d = ttnn.open_device(device_id=0)
print("GRID", d.compute_with_storage_grid_size(), d.arch())
print("DRAM grid", d.dram_grid_size())
ttnn.close_device(d)
