import torch, ttnn

dev = ttnn.open_device(device_id=0)
x = ttnn.from_torch(
    torch.randn(128, 64).bfloat16(),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.L1_MEMORY_CONFIG,
)
print("R", repr(x.spec))
print("R", str(x.spec))
ttnn.close_device(dev)
