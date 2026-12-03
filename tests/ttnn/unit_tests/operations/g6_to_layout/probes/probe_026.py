import torch, ttnn
from ttnn.operations.g6_to_layout.g6_to_layout import g6_to_layout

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
    out = torch.zeros_like(m)
    for i in range(m.numel()):
        mm = int(m.flatten()[i])
        s = int(sh.flatten()[i])
        if mode == "double":
            mm = (mm + 1) >> 1
            if s - 1 > 0:
                mm = (mm + (1 << (s - 2))) >> (s - 1) if s - 1 < 31 else 0
        elif mode == "half_up":
            mm = (mm + (1 << (s - 1))) >> s if s < 31 else 0
        elif mode == "rne":
            if s >= 31:
                mm = 0
            else:
                q_ = mm >> s
                r = mm - (q_ << s)
                h = 1 << (s - 1)
                mm = q_ + 1 if (r > h or (r == h and q_ & 1)) else q_
        elif mode == "trunc":
            mm = mm >> s if s < 31 else 0
        out.view(-1)[i] = min(mm, 127)
    val = out.float() * torch.pow(2.0, (E - 127 - 6).float())
    return torch.where(sign == 1, -val, val)


for s in [(1, 1, 1, 32), (1, 1, 1, 32), (1, 1, 32, 32), (1, 1, 1, 64)]:
    x = torch.randn(s, dtype=torch.bfloat16) * 10
    t = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    a = ttnn.to_torch(g6_to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)).float()
    b = ttnn.to_torch(ttnn.to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)).float()
    x16 = x.view(torch.int16)
    for mode in ["double", "half_up", "rne", "trunc"]:
        r = q(x16, mode).reshape(s)
        if mode == "double" and s[-1] == 32 and s[-2] == 1:
            print("V x", [round(v, 3) for v in x.flatten()[:16].float().tolist()])
            print("V g6", a.flatten()[:16].tolist())
            print("V nat", b.flatten()[:16].tolist())
        print("V", s, mode, "g6 diff", int((a != r).sum()), "native diff", int((b != r).sum()), "of", a.numel())
ttnn.close_device(dev)
