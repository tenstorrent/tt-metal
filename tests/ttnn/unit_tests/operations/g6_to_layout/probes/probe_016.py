import torch, ttnn
from ttnn.operations.g6_to_layout.g6_to_layout import g6_to_layout

dev = ttnn.open_device(device_id=0)
torch.manual_seed(0)
for trial in range(3):
    x = torch.randn(1, 1, 1, 256, dtype=torch.bfloat16) * (10**trial)
    t = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    a = g6_to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
    b = ttnn.to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
    print(a.shape, a.padded_shape, a.dtype, b.shape, b.padded_shape, b.dtype, a.memory_config() == b.memory_config())
    ta, tb = ttnn.to_torch(a), ttnn.to_torch(b)
    d = ta.float() != tb.float()
    print("ndiff", int(d.sum()), "idx", d.nonzero()[:8].tolist())
    idx = d.nonzero()[:6]
    for i in idx:
        print(x[tuple(i)].item(), ta[tuple(i)].item(), tb[tuple(i)].item())
    # raw host pages
    ra = a.cpu().to_torch() if False else None
# same-layout native
y = ttnn.from_torch(
    torch.randn(1, 128, 5120, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev
)
z = ttnn.to_layout(y, ttnn.TILE_LAYOUT)
print("same obj", z is y, z.buffer_address() == y.buffer_address())
z2 = ttnn.to_layout(y, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
print("dtype change", z2.dtype, z2.buffer_address() == y.buffer_address())
z3 = ttnn.to_layout(y, ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
print("memcfg change", z3.memory_config().buffer_type, z3.buffer_address() == y.buffer_address())
r = ttnn.from_torch(
    torch.randn(1, 1, 64, 64, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev
)
r2 = ttnn.to_layout(r, ttnn.ROW_MAJOR_LAYOUT)
print("RM same", r2.buffer_address() == r.buffer_address())
ttnn.close_device(dev)
