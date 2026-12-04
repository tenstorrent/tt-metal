import torch, ttnn
from ttnn.operations.g6_embedding import g6_embedding

device = ttnn.open_device(device_id=0)
for seed, scale, D in ((1234, 0.2, 32), (0, 1, 96), (1, 10, 64), (2, 0.001, 128), (3, 100, 1344)):
    torch.manual_seed(seed)
    ti = torch.randint(0, 64, (3, 70))
    tw = ((torch.rand((64, D)) - 0.5) * scale).to(torch.bfloat16)
    i = ttnn.from_torch(ti, dtype=ttnn.uint32, device=device)
    ww = ttnn.from_torch(tw, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    for dt in (ttnn.bfloat8_b, ttnn.float32):
        a = ttnn.to_torch(g6_embedding(i, ww, layout=ttnn.TILE_LAYOUT, dtype=dt)).float()
        b = ttnn.to_torch(ttnn.embedding(i, ww, layout=ttnn.TILE_LAYOUT, dtype=dt)).float()
        print("CASE", seed, scale, D, dt, "diffcount", (a != b).sum().item())
ttnn.close_device(device)
