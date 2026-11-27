import ttnn

device = ttnn.open_device(device_id=0)
for noc in (ttnn.NOC.NOC_0, ttnn.NOC.NOC_1):
    try:
        a = device.get_optimal_dram_bank_to_logical_worker_assignment(noc)
        print("XX", noc, [(c.x, c.y) for c in a])
    except Exception as e:
        print("XX err", e)
for ch in range(8):
    try:
        print("XX dramcore", ch, device.dram_core_from_logical_core(ttnn.CoreCoord(ch, 0)))
    except Exception as e:
        print("XX err", e)
ttnn.close_device(device)
