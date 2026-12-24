import ttnn

d = ttnn.open_device(device_id=0)
print(
    "GRID",
    d.compute_with_storage_grid_size(),
    "CLK",
    d.get_clock_rate_mhz() if hasattr(d, "get_clock_rate_mhz") else None,
    "DRAMBANKS",
    d.dram_grid_size() if hasattr(d, "dram_grid_size") else None,
)
ttnn.close_device(d)
