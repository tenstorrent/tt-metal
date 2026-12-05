import ttnn

d = ttnn.open_device(device_id=0)
print("NB dram_grid", d.dram_grid_size(), "grid", d.compute_with_storage_grid_size())
try:
    mv = ttnn._ttnn.device.get_memory_view(d, ttnn.BufferType.DRAM)
    print("NB memview", mv.num_banks)
except Exception as e:
    print("NB memview err", e)
ttnn.close_device(d)
