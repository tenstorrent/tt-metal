import torch, ttnn
from ttnn.operations.g6_embedding import g6_embedding

device = ttnn.open_device(device_id=0)
torch.manual_seed(1234)
ti = torch.randint(0, 64, (1, 32))
tw = (torch.rand((64, 32)) * 0.2 - 0.1).to(torch.bfloat16)
i = ttnn.from_torch(ti, dtype=ttnn.uint32, device=device)
ww = ttnn.from_torch(tw, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
a = ttnn.to_torch(g6_embedding(i, ww, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)).float()
b = ttnn.to_torch(ttnn.embedding(i, ww, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)).float()
ref = torch.nn.functional.embedding(ti, tw).float()
q = ttnn.to_torch(
    ttnn.from_torch(torch.nn.functional.embedding(ti, tw), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
).float()
print(
    "CASE diffcount",
    (a != b).sum().item(),
    "g6 vs hostq",
    (a != q).sum().item(),
    "native vs hostq",
    (b != q).sum().item(),
)
idx = (a != b).nonzero()[:6]
for p in idx:
    print(
        "CASE",
        p.tolist(),
        "g6",
        a[tuple(p)].item(),
        "nat",
        b[tuple(p)].item(),
        "ref",
        ref[tuple(p)].item(),
        "hostq",
        q[tuple(p)].item(),
        "rowmax",
        ref[0, p[1], (p[2] // 16) * 16 : (p[2] // 16) * 16 + 16].abs().max().item(),
    )
ttnn.close_device(device)
