import ttnn
d = ttnn.open_device(device_id=0)
print("ARCH", d.arch(), "GRID", d.compute_with_storage_grid_size())
print("worker 0,0 ->", d.worker_core_from_logical_core(ttnn.CoreCoord(0,0)), "10,9->", d.worker_core_from_logical_core(ttnn.CoreCoord(10,9)))
try:
    print("dram", d.dram_grid_size(), d.num_dram_channels())
except Exception as e: print(e)
ttnn.close_device(d)
