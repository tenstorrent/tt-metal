import ttnn, torch
from eval.sharding import auto_shard_config

dev = ttnn.open_device(device_id=0)
print(dev.compute_with_storage_grid_size())
for shape, layout, dt in [
    ((1, 1, 32 * 49, 2048), ttnn.TILE_LAYOUT, ttnn.bfloat8_b),
    ((1, 1, 16 * 49, 2048), ttnn.TILE_LAYOUT, ttnn.bfloat8_b),
    ((1, 1, 1600, 256), ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16),
]:
    mc = auto_shard_config(list(shape), ttnn.TensorMemoryLayout.WIDTH_SHARDED, layout=layout, dtype=dt, device=dev)
    print(shape, mc)
ttnn.close_device(dev)
