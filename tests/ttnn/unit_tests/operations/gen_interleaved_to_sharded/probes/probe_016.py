import torch, ttnn

print(ttnn.interleaved_to_sharded.__doc__[:3000])
device = ttnn.open_device(device_id=0)
x = ttnn.from_torch(torch.randn(1, 1, 128, 64).bfloat16(), layout=ttnn.TILE_LAYOUT, device=device)
y = ttnn.interleaved_to_sharded(
    x, ttnn.CoreCoord(2, 1), [32, 64], ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.ShardOrientation.ROW_MAJOR
)
print(y.memory_config())
g = device.compute_with_storage_grid_size()
print("grid", g)
y = ttnn.interleaved_to_sharded(x, g, [32, 64], ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.ShardOrientation.ROW_MAJOR)
print(y.memory_config())
print(ttnn.num_cores_to_corerangeset(5, g, True))
ttnn.close_device(device)
