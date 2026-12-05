import torch, ttnn

dev = ttnn.open_device(device_id=0)
x = ttnn.from_torch(
    torch.randn((1, 1, 1, 5120), dtype=torch.bfloat16),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
mc = x.spec.memory_config
k = (x.spec.dtype, x.spec.layout, mc.buffer_type, mc.memory_layout)
d = {k: 1}
print(
    "OUT",
    k,
    hash(k),
    d[(x.dtype, x.layout, x.memory_config().buffer_type, x.memory_config().memory_layout)],
    len(x.spec.shape),
    x.spec.shape.rank,
)
ttnn.close_device(dev)
