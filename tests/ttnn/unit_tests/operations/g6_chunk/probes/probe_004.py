import ttnn

dev = ttnn.open_device(device_id=0)
print(
    "BANKS",
    dev.dram_grid_size(),
    dev.compute_with_storage_grid_size(),
    ttnn.split_work_to_cores(dev.compute_with_storage_grid_size(), 9216, row_wise=True)[4:],
    ttnn.split_work_to_cores(dev.compute_with_storage_grid_size(), 36864, row_wise=True)[4:],
)
ttnn.close_device(dev)
