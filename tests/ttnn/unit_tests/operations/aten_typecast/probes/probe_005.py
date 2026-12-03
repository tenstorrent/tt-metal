import ttnn

device = ttnn.open_device(device_id=0)
try:
    g = device.compute_with_storage_grid_size()
    print("grid", g.x, g.y)
    for b in range(8):
        try:
            print("bank", b, "dram_core_from_logical_core", device.dram_core_from_logical_core(ttnn.CoreCoord(b, 0)))
        except Exception as e:
            print("bank", b, "err", e)
    for lx in range(g.x):
        print(
            "worker logical x",
            lx,
            "->",
            device.worker_core_from_logical_core(ttnn.CoreCoord(lx, 0)),
            device.worker_core_from_logical_core(ttnn.CoreCoord(lx, g.y - 1)),
        )
    try:
        print("optimal", device.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0))
    except Exception as e:
        try:
            print("optimal", device.get_optimal_dram_bank_to_logical_worker_assignment())
        except Exception as e2:
            print("optimal err", e, e2)
finally:
    ttnn.close_device(device)
