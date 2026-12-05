import torch, ttnn

dev = ttnn.open_device(device_id=0)
print("grid", dev.compute_with_storage_grid_size())
torch.manual_seed(0)
H, W = 64, 64
pats = torch.tensor(
    [
        0x0000,
        0x8000,
        0x0001,
        0x8001,
        0x007F,
        0x807F,
        0x0040,
        0x7F80,
        0xFF80,
        0x7FC0,
        0x7F81,
        0xFFC1,
        0x7FFF,
        0x7F7F,
        0xFF7F,
        0x3F80,
    ],
    dtype=torch.int32,
)
bits = pats[torch.randint(0, len(pats), (H * W,))].to(torch.int16).reshape(1, 1, H, W)
x = bits.view(torch.bfloat16)
t = ttnn.from_torch(
    x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
)
for name, fn in [("tilize", lambda a: ttnn.tilize(a)), ("to_layout", lambda a: ttnn.to_layout(a, ttnn.TILE_LAYOUT))]:
    y = fn(t)
    yb = ttnn.to_torch(y).view(torch.int16)
    diff = yb != bits
    print(name, "mismatches", int(diff.sum()))
    if diff.any():
        idx = diff.nonzero()[:8]
        for i in idx:
            i = tuple(i.tolist())
            print(hex(int(bits[i]) & 0xFFFF), "->", hex(int(yb[i]) & 0xFFFF))
ttnn.close_device(dev)
