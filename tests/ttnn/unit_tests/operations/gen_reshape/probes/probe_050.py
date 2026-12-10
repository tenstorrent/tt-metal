import torch, ttnn, math

device = ttnn.open_device(device_id=0)


def model(vals, out_shape, keep_negzero):
    v = vals.reshape(out_shape).float()
    W = v.shape[-1]
    W16 = -(-W // 16) * 16
    p = torch.nn.functional.pad(v, (0, W16 - W)).reshape(-1, 16)
    a = p.abs()
    e = torch.where(
        a > 0, torch.floor(torch.log2(torch.where(a > 0, a, torch.ones_like(a)))), torch.full_like(a, -1000)
    )
    E = e.max(dim=1, keepdim=True).values
    scale = torch.pow(2.0, E - 2)
    m = torch.floor(a / scale + 0.5)
    r = torch.copysign(m * scale, p)
    if not keep_negzero:
        r = torch.where(m == 0, torch.zeros_like(r), r)
    return r.reshape(*v.shape[:-1], W16)[..., :W]


SHAPES = [
    ((1, 2, 24), (1, 1, 48)),
    ((1, 64, 24), (1, 32, 48)),
    ((1, 185), (1, 1, 185, 1)),
    ((1, 6, 7), (1, 42)),
    ((1, 3, 1000), (1, 1000, 3)),
]
for i, (si, so) in enumerate(SHAPES):
    g = torch.Generator().manual_seed(i)
    t = torch.randn(si, generator=g) * torch.pow(2.0, torch.randint(-6, 7, si, generator=g).float())
    x = ttnn.from_torch(t, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device)
    xin = ttnn.to_torch(x).float()
    y = ttnn.reshape(x, list(so))
    yo = ttnn.to_torch(y).float()
    print(
        si,
        so,
        "negzeros in input",
        ((xin == 0) & (torch.signbit(xin))).sum().item(),
        "negzero out",
        ((yo == 0) & torch.signbit(yo)).sum().item(),
    )
    for kz in (False, True):
        mod = model(xin, so, kz).reshape(yo.shape)
        bad = yo.view(torch.int32) != mod.contiguous().view(torch.int32)
        print("  keep_negzero", kz, "bad", bad.sum().item())
        idx = bad.nonzero()[:6]
        for j in idx:
            j = tuple(j.tolist())
            print("    ", j, "stock", yo[j].item(), "model", mod[j].item())
ttnn.close_device(device)
