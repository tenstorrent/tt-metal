import torch, ttnn

d = ttnn.open_device(device_id=0)
t = ttnn.from_torch(torch.ones(1, 1, 32, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=d)
print("ADD", ttnn.to_torch(ttnn.add(t, t)).flatten()[:4])
ttnn.close_device(d)
