import ttnn
d = ttnn.open_device(device_id=0)
print("GRID", d.compute_with_storage_grid_size(), d.arch())
print("DRAM grid", d.dram_grid_size())
print("L1 per core", d.l1_size_per_core() if hasattr(d,'l1_size_per_core') else None)
ttnn.close_device(d)
