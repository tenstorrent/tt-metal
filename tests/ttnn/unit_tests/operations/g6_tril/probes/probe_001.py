import ttnn

d = ttnn.open_device(device_id=0)
print("BANKS", d.dram_grid_size(), d.num_dram_channels() if hasattr(d, "num_dram_channels") else "")
ttnn.close_device(d)
