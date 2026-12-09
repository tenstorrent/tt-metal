import torch, ttnn

d = ttnn.open_device(device_id=0)
x = ttnn.from_torch(
    torch.randn(1, 1, 64, 64),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=d,
    memory_config=ttnn.L1_MEMORY_CONFIG,
)
a = x.shape
b = x.shape
print("P shape", a is b, hash(a) == hash(b), a == b)
a = x.memory_config()
b = x.memory_config()
print("P mc", a is b, hash(a) == hash(b), a == b)
a = x.tile
b = x.tile
print("P tile", a is b, hash(a) == hash(b), a == b)
a = x.padded_shape
b = x.padded_shape
print("P pshape", hash(a) == hash(b))
print("P none-key", hash((None, x.memory_config(), x.dtype)) == hash((None, x.memory_config(), x.dtype)))
ttnn.close_device(d)
