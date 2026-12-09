import torch, ttnn

d = ttnn.CreateDevice(device_id=0, trace_region_size=4 * 1024 * 1024)
t = ttnn.from_torch(torch.ones(32, 32, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=d)
print("ROUNDTRIP_OK", ttnn.to_torch(t).sum().item())
ttnn.close_device(d)
