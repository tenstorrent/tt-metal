import torch, ttnn, math

dev = ttnn.open_device(device_id=0)
cr = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))])
m = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(cr, [32, 640], ttnn.ShardOrientation.ROW_MAJOR),
)
x = ttnn.from_torch(torch.randn(1, 16, 5120), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=m)
y = ttnn.reshape(x, [16, 1, 5120])
nat = y.memory_config()
print("NATIVE JSON", nat.to_json())
leg = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(cr, [512, 640], ttnn.ShardOrientation.ROW_MAJOR),
)
print("LEG JSON", leg.to_json())
print("leg == nat", leg == nat)
nd = ttnn.MemoryConfig(ttnn.BufferType.L1, ttnn.NdShardSpec(ttnn.Shape([512, 640]), cr))
print("ND", nd, "nd==nat", nd == nat)
print("buffer pages in/out", x.buffer_num_pages(), y.buffer_num_pages())
# ragged height: buffer pages
m3 = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(
        ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 0))]),
        [32, 64],
        ttnn.ShardOrientation.ROW_MAJOR,
    ),
)
x3 = ttnn.from_torch(
    torch.randn(1, 1, 96, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=m3
)
y3 = ttnn.reshape(x3, [8, 1, 256, 3])
print("ragged", y3.memory_config().shard_spec.shape, "pages", y3.buffer_num_pages(), "padded", y3.padded_shape)
ttnn.close_device(dev)
