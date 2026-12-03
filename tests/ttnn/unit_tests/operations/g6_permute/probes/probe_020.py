import torch, ttnn

dev = ttnn.open_device(device_id=0)


def info(t):
    return (
        t.buffer_address() if t.is_allocated() and t.storage_type() == ttnn.StorageType.DEVICE else None,
        tuple(t.shape),
        tuple(t.padded_shape),
        t.dtype,
        t.layout,
        t.memory_config(),
    )


x = ttnn.from_torch(torch.rand(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
print("in", info(x))
print("identity", info(ttnn.permute(x, (0, 1, 2, 3))))
print("identity L1", info(ttnn.permute(x, (0, 1, 2, 3), memory_config=ttnn.L1_MEMORY_CONFIG)))
y = ttnn.from_torch(torch.rand(1, 1, 3), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
print("in3", info(y))
print("id3", info(ttnn.permute(y, (0, 1, 2))))
z = ttnn.from_torch(torch.rand(1, 0, 30, 32), layout=ttnn.TILE_LAYOUT, device=dev)
print("zero", info(z))
print("zero out", info(ttnn.permute(z, (0, 1, 3, 2))))
r = ttnn.from_torch(torch.rand(2, 1280, 8, 8), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
print("rm id", info(r), info(ttnn.permute(r, (0, 1, 2, 3))))
# sharded height RM without memory_config
n, c, h, w = 16, 4, 64, 64
mc = ttnn.create_sharded_memory_config((n, c, h, w), ttnn.CoreGrid(x=8, y=8), strategy=ttnn.ShardStrategy.HEIGHT)
s = ttnn.from_torch(
    torch.rand(n, c, h, w), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc
)
v = ttnn.experimental.view(s, n, c, h * 2, w // 2)
print("view", info(v))
print("sh perm 1023", info(ttnn.permute(v, (1, 0, 2, 3))))
print("sh perm 0132", info(ttnn.permute(v, (0, 1, 3, 2))))
st = ttnn.from_torch(torch.rand(n, c, h, w), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
print("sht perm 0132", info(ttnn.permute(st, (0, 1, 3, 2))))
print("sht perm 1023", info(ttnn.permute(st, (1, 0, 2, 3))))
print("sht perm 0213", info(ttnn.permute(st, (0, 2, 1, 3))))
# pad value int32
a = ttnn.from_torch(
    torch.randint(0, 100, (2, 3, 32, 64), dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=dev
)
o = ttnn.permute(a, (0, 2, 1, 3), pad_value=7.0)
print("int32 pad", ttnn.from_device(o).to_torch_with_padded_shape()[0, 0, 3:6, :4])
a = ttnn.from_torch(
    torch.randint(0, 100, (2, 3, 32, 64), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=dev
)
o = ttnn.permute(a, (0, 2, 1, 3), pad_value=7.0)
print("uint32 pad", ttnn.from_device(o).to_torch_with_padded_shape()[0, 0, 3:6, :4])
b = ttnn.from_torch(torch.rand(2, 3, 32, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
o = ttnn.permute(b, (1, 0, 2, 3), pad_value=7.0)
print("bf16 batch-only pad", ttnn.from_device(o).to_torch_with_padded_shape().shape)
b = ttnn.from_torch(torch.rand(2, 3, 30, 60), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
o = ttnn.permute(b, (1, 0, 2, 3), pad_value=7.0)
print("bf16 batch-only pad nonaligned", ttnn.from_device(o).to_torch_with_padded_shape()[0, 0, 28:, 58:])
o = ttnn.permute(b, (0, 1, 3, 2), pad_value=7.0)
print("bf16 transpose pad nonaligned", ttnn.from_device(o).to_torch_with_padded_shape()[0, 0, 58:, 28:])
ttnn.close_device(dev)
