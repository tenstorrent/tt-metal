import ttnn

dev = ttnn.open_device(device_id=0)
try:
    g = dev.compute_with_storage_grid_size()
    print("grid", g.x, g.y)
    for noc in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1):
        a = dev.get_optimal_dram_bank_to_logical_worker_assignment(noc)
        print(noc, len(a), [(c.x, c.y) for c in a])
    print("dram channels", dev.num_dram_channels() if hasattr(dev, "num_dram_channels") else "n/a")
    for name in dir(dev):
        if "dram" in name.lower() or "bank" in name.lower():
            print("attr", name)
    for nc in range(8):
        try:
            l = dev.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
        except Exception as e:
            pass
    print("phys of logical (0,0)", dev.worker_core_from_logical_core(ttnn.CoreCoord(0, 0)))
    print("phys of logical (10,9)", dev.worker_core_from_logical_core(ttnn.CoreCoord(g.x - 1, g.y - 1)))
    for x in range(g.x):
        print("col", x, dev.worker_core_from_logical_core(ttnn.CoreCoord(x, 0)))
    for y in range(g.y):
        print("row", y, dev.worker_core_from_logical_core(ttnn.CoreCoord(0, y)))
finally:
    ttnn.close_device(dev)
