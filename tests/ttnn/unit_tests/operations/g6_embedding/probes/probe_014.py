import torch, ttnn
from ttnn.operations.g6_embedding import g6_embedding

device = ttnn.open_device(device_id=0)
for seed in range(3):
    torch.manual_seed(seed)
    ti = torch.randint(0, 64, (2, 100))
    tw = torch.randn(64, 96, dtype=torch.bfloat16) * (10**seed)
    i = ttnn.from_torch(ti, dtype=ttnn.uint32, device=device)
    ww = ttnn.from_torch(tw, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    for dt in (ttnn.bfloat8_b, ttnn.float32):
        a = ttnn.to_torch(g6_embedding(i, ww, layout=ttnn.TILE_LAYOUT, dtype=dt)).float()
        b = ttnn.to_torch(ttnn.embedding(i, ww, layout=ttnn.TILE_LAYOUT, dtype=dt)).float()
        print("CASE", seed, dt, "diffcount", (a != b).sum().item(), "max", (a - b).abs().max().item())
ttnn.close_device(device)
