import torch, ttnn
from ttnn.operations.g6_to_layout.g6_to_layout import g6_to_layout, select_plan

orig = ttnn.ComputeConfigDescriptor


def mk(**kw):
    c = orig(**kw)
    c.bfp8_pack_precise = True
    print("V precise set", c.bfp8_pack_precise)
    return c


ttnn.ComputeConfigDescriptor = mk
dev = ttnn.open_device(device_id=0)
torch.manual_seed(1)


def q(x16, mode):
    # x16 int16 bf16 bits, groups of 16 along last dim; returns float
    xi = x16.to(torch.int32) & 0xFFFF
    sign = (xi >> 15) & 1
    e = (xi >> 7) & 0xFF
    m = (xi & 0x7F) | 0x80
    m = torch.where(e == 0, torch.zeros_like(m), m)
    shp = xi.shape
    eg = e.reshape(-1, 16)
    E = eg.max(dim=1, keepdim=True).values.expand_as(eg).reshape(shp)
    sh = E - e + 1
    sh = sh.clamp(max=30)
    if mode == "double":
        mm = (m + 1) >> 1
        s1 = sh - 1
        mm = torch.where(s1 > 0, (mm + (1 << (s1 - 1).clamp(min=0))) >> s1, mm)
    elif mode == "half_up":
        mm = (m + (1 << (sh - 1))) >> sh
    else:
        mm = m >> sh
    out = mm.clamp(max=127)
    val = out.float() * torch.pow(2.0, (E - 127 - 6).float())
    return torch.where(sign == 1, -val, val)


for s in [(1, 1, 1, 256), (1, 1, 32, 32 * 330)]:
    x = torch.randn(s, dtype=torch.bfloat16) * 10
    t = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    a = ttnn.to_torch(g6_to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)).float()
    print(
        "V plan",
        {
            k: v
            for k, v in select_plan(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b).items()
            if "block" in k or "regime" in k
        },
    )
    ttnn.ComputeConfigDescriptor = orig
    b = ttnn.to_torch(ttnn.to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)).float()
    ttnn.ComputeConfigDescriptor = mk
    x16 = x.view(torch.int16)
    for mode in ["double", "half_up"]:
        r = q(x16, mode).reshape(s)
        print("V", s, mode, "g6 diff", int((a != r).sum()), "native diff", int((b != r).sum()), "of", a.numel())
ttnn.close_device(dev)
