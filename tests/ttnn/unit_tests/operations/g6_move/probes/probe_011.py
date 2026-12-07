import ttnn

dev = ttnn.open_device(device_id=0)
a = dev.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_0) if True else None
print("A", a)
try:
    print("A noc1", dev.get_optimal_dram_bank_to_logical_worker_assignment(ttnn.NOC.NOC_1))
except Exception as e:
    print("A err", e)
ttnn.close_device(dev)
