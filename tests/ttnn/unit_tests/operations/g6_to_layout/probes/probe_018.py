import torch, ttnn
from ttnn.operations.g6_to_layout.g6_to_layout import g6_to_layout

dev = ttnn.open_device(device_id=0)
torch.manual_seed(1)
x = torch.randn(1, 1, 1, 256, dtype=torch.bfloat16) * 10
t = ttnn.from_torch(
    x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
)
a = ttnn.to_torch(g6_to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)).flatten()
b = ttnn.to_torch(ttnn.to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)).flatten()
h = ttnn.to_torch(ttnn.from_torch(x, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)).flatten()
xf = x.flatten()
for g in range(4):
    s = slice(16 * g, 16 * g + 16)
    print("G", g)
    print("E x  ", [round(v, 4) for v in xf[s].float().tolist()])
    print("E g6 ", a[s].float().tolist())
    print("E nat", b[s].float().tolist())
    print("E host", h[s].float().tolist())
print("E nat==host", int((b == h).sum()), "g6==host", int((a == h).sum()))
ttnn.close_device(dev)
