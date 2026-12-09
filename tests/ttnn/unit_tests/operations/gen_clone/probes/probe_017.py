import torch, ttnn

dev = ttnn.open_device(device_id=0)
torch.manual_seed(0)
x = ttnn.from_torch(torch.randn(2, 64, 96) * 300, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
xi = ttnn.from_torch(
    torch.randint(-3000000, 3000000, (2, 64, 96), dtype=torch.int32),
    dtype=ttnn.int32,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
)


def show(tag):
    a = ttnn.to_torch(ttnn.clone(x, dtype=ttnn.int32)).flatten()[:3].tolist()
    b = ttnn.to_torch(ttnn.clone(xi, dtype=ttnn.float32)).view(torch.int32).flatten()[:3].tolist()
    print("R", tag, a, b)


show("first")
for k in range(3):
    junk = ttnn.from_torch(torch.randn(4, 64, 96) * (10**k), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    ttnn.to_torch(ttnn.clone(junk, dtype=ttnn.float32))
    ttnn.to_torch(ttnn.exp(junk))
    show(f"after junk {k}")
ttnn.close_device(dev)
