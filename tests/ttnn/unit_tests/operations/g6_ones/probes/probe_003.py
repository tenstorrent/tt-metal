import ttnn

d = ttnn.open_device(device_id=0)
print("XX", d.dram_grid_size(), [a for a in dir(d) if "dram" in a.lower() or "bank" in a.lower()])
try:
    print("XX banks", d.num_dram_channels())
except Exception as e:
    print("XX", e)
ttnn.close_device(d)
