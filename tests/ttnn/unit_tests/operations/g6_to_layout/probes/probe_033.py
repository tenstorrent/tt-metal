import torch, ttnn

dev = ttnn.open_device(device_id=0)
torch.manual_seed(3)


def q(x16):  # single half-up, saturating
    xi = x16.to(torch.int32) & 0xFFFF
    sign = (xi >> 15) & 1
    e = (xi >> 7) & 0xFF
    m = (xi & 0x7F) | 0x80
    m = torch.where(e == 0, torch.zeros_like(m), m)
    shp = xi.shape
    eg = e.reshape(-1, 16)
    E = eg.max(dim=1, keepdim=True).values.expand_as(eg).reshape(shp)
    sh = (E - e + 1).clamp(max=30)
    out = ((m + (1 << (sh - 1))) >> sh).clamp(max=127)
    val = out.float() * torch.pow(2.0, (E - 127 - 6).float())
    return torch.where(sign == 1, -val, val)


res = {}
for H in [32, 64, 32 * 8]:
    for wt in list(range(1, 24)) + [
        32,
        33,
        48,
        64,
        100,
        109,
        110,
        111,
        112,
        113,
        128,
        219,
        220,
        221,
        222,
        256,
        330,
        440,
    ]:
        s = (1, 1, H, 32 * wt)
        x = torch.randn(s, dtype=torch.bfloat16) * 10
        t = ttnn.from_torch(
            x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        b = ttnn.to_torch(ttnn.to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)).float()
        d = b != q(x.view(torch.int16)).reshape(s)
        nz = d.reshape(-1, s[-1]).nonzero()
        tc = sorted(set((nz[:, 1] // 32).tolist()))
        tr = sorted(set((nz[:, 0] // 32).tolist()))
        print("V H", H, "wt", wt, "double tile cols", tc[:12], "rows", tr[:12], len(tr))
ttnn.close_device(dev)
