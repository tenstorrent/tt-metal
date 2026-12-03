import ttnn

device = ttnn.open_device(device_id=0)
try:
    print("dram_grid_size", device.dram_grid_size())
    for name in ("num_dram_channels", "num_banks", "get_num_banks"):
        print(name, hasattr(device, name))
    print([a for a in dir(device) if "dram" in a.lower() or "bank" in a.lower()])
    print("num_dram_channels", device.num_dram_channels())
finally:
    ttnn.close_device(device)
