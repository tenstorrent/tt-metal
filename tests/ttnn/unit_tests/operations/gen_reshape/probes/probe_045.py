import torch, ttnn

d = ttnn.open_device(device_id=0)
t = ttnn.from_torch(torch.ones(32, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=d)
print("ROUNDTRIP_OK", ttnn.to_torch(t).sum().item())
ttnn.close_device(d)
