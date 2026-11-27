import ttnn

device = ttnn.open_device(device_id=0)
print("XX", [m for m in dir(device) if "core" in m.lower() or "dram" in m.lower()])
try:
    for ch in range(8):
        print(
            "XX dram",
            ch,
            device.dram_core_from_dram_channel(ch) if hasattr(device, "dram_core_from_dram_channel") else None,
        )
except Exception as e:
    print("XX err", e)
for y in range(10):
    print(
        "XX row",
        y,
        [(lambda c: (c.x, c.y))(device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))) for x in range(11)],
    )
ttnn.close_device(device)
