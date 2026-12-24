import ttnn
from ttnn.operations.rms_norm_rows.rms_norm_rows_program_descriptor import _choose_split

d = ttnn.open_device(device_id=0)
g = d.compute_with_storage_grid_size()
print(
    "GRID",
    g,
    "DRAM_ALIGN",
    ttnn.get_dram_alignment(),
    "clock",
    d.get_clock_rate_mhz() if hasattr(d, "get_clock_rate_mhz") else "na",
)
for s in [(640, 5632), (32, 5632), (64, 5632), (1280, 5632), (640, 1408), (640, 7168), (96, 2048), (32, 64)]:
    print("SPLIT", s, _choose_split(s[0] // 32, s[1] // 32, g.x * g.y))
ttnn.close_device(d)
