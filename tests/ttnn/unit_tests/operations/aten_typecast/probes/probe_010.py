import ttnn

dev = ttnn.open_device(device_id=0)
try:
    print([n for n in dir(dev) if "core" in n.lower() or "grid" in n.lower() or "noc" in n.lower()])
    print("grid_size", dev.grid_size() if hasattr(dev, "grid_size") else None, "dram_grid", dev.dram_grid_size())
    for b in range(8):
        try:
            print("dram logical", b, dev.dram_core_from_logical_core(ttnn.CoreCoord(b, 0)))
        except Exception as e:
            print("err", e)
            break
    for x in range(11):
        print(
            "virt col",
            x,
            dev.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)),
            dev.virtual_core_from_logical_core(ttnn.CoreCoord(x, 0), ttnn.CoreType.Worker)
            if hasattr(dev, "virtual_core_from_logical_core")
            else "",
        )
finally:
    ttnn.close_device(dev)
