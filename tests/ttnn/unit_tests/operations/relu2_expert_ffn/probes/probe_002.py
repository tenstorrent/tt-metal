import ttnn
d = ttnn.open_device(device_id=0)
print("ARCH", d.arch(), "GRID", d.compute_with_storage_grid_size(), "DRAM", d.dram_grid_size() if hasattr(d,'dram_grid_size') else None)
print("worker 0,0 ->", d.worker_core_from_logical_core(ttnn.CoreCoord(0,0)), "10,9->", d.worker_core_from_logical_core(ttnn.CoreCoord(10,9)))
print("l1 size", d.l1_size_per_core() if hasattr(d,'l1_size_per_core') else None)
ttnn.close_device(d)
