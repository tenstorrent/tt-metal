import ttnn

d = ttnn.open_device(device_id=0)
print(
    "GRID",
    d.compute_with_storage_grid_size(),
    "DRAM_ALIGN",
    ttnn.get_dram_alignment(),
    "L1_ALIGN",
    ttnn.get_l1_alignment(),
    "ARCH",
    d.arch(),
)
print("dram grid", d.dram_grid_size())
try:
    print("clock", d.get_clock_rate_mhz())
except Exception as e:
    print(e)
ttnn.close_device(d)
