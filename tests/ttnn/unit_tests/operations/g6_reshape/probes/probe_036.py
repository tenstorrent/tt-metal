import torch, ttnn

dev = ttnn.open_device(device_id=0)
mc = ttnn.create_sharded_memory_config(
    [32, 96], ttnn.CoreGrid(x=3, y=1), ttnn.ShardStrategy.WIDTH, use_height_and_width_as_shard_shape=True
)
x = ttnn.from_torch(torch.randn(32, 96), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
imc = x.memory_config()


def tryit(tag, m):
    try:
        y = ttnn.allocate_tensor_on_device(ttnn.TensorSpec(ttnn.Shape([1, 90]), ttnn.float32, ttnn.TILE_LAYOUT, m), dev)
        print("P", tag, y.memory_config().shard_spec.shape, y.memory_config() == imc)
    except Exception as e:
        print("P", tag, "RAISE", str(e)[:200])


tryit("input mc", imc)
tryit("nd", ttnn.MemoryConfig(imc.buffer_type, imc.nd_shard_spec))
y = ttnn.allocate_tensor_on_device(ttnn.TensorSpec(ttnn.Shape([32, 96]), ttnn.float32, ttnn.TILE_LAYOUT, imc), dev)
print("P same shape", y.memory_config() == imc)
v = ttnn.view(y, ttnn.Shape([32, 96]))
print("P input spec padded", x.spec)
ttnn.close_device(dev)
