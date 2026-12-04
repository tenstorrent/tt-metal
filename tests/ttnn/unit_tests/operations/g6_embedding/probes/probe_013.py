import torch, ttnn
from ttnn.operations.g6_embedding import g6_embedding

device = ttnn.open_device(device_id=0)
torch.manual_seed(0)
ti = torch.randint(0, 64, (1, 32))
tw = torch.randn(64, 32, dtype=torch.bfloat16)
i = ttnn.from_torch(ti, dtype=ttnn.uint32, device=device)
ww = ttnn.from_torch(tw, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
a = ttnn.to_torch(g6_embedding(i, ww, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)).float()
b = ttnn.to_torch(ttnn.embedding(i, ww, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)).float()
ref = torch.nn.functional.embedding(ti, tw).float()
q = ttnn.to_torch(
    ttnn.from_torch(torch.nn.functional.embedding(ti, tw), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
).float()
print("CASE diff g6-native max", (a - b).abs().max().item(), "count", (a != b).sum().item())
print(
    "CASE g6 vs hostquant",
    (a - q).abs().max().item(),
    (a != q).sum().item(),
    "native vs hostquant",
    (b - q).abs().max().item(),
    (b != q).sum().item(),
)
print("CASE g6 vs ref", (a - ref).abs().max().item(), "native vs ref", (b - ref).abs().max().item())
idx = (a != b).nonzero()[:4]
for p in idx:
    print("CASE", p.tolist(), a[tuple(p)].item(), b[tuple(p)].item(), ref[tuple(p)].item())
ttnn.close_device(device)
