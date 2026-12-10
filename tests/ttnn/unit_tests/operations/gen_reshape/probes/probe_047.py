import torch, ttnn, math

device = ttnn.open_device(device_id=0)


def model(vals, out_shape):
    # vals: decoded input values reshaped to out_shape; requant per output face-row (16 cols of a row), bfp4 = 3-bit mantissa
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
    r = torch.sign(p) * m * scale
    r = torch.where(m == 0, torch.zeros_like(r), r)
    return r.reshape(*v.shape[:-1], W16)[..., :W]


SHAPES = [
    ((1, 2, 50, 64), (1, 1, 100, 64)),
    ((1, 2, 24), (1, 1, 48)),
    ((1, 64, 24), (1, 32, 48)),
    ((1, 4, 100), (1, 1, 400)),
    ((1, 185), (1, 1, 185, 1)),
    ((3, 7, 40), (1, 21, 40)),
    ((1, 1, 48, 24), (1, 1, 24, 48)),
    ((1, 6, 7), (1, 42)),
    ((1, 3, 1000), (1, 1000, 3)),
    ((1, 1, 33, 17), (1, 1, 17, 33)),
    ((1, 1, 64, 128), (1, 1, 128, 64)),
    ((2, 32, 64), (64, 64)),
    ((64,), (2, 32)),
    ((1, 1, 32, 32), (1024,)),
    ((2, 3, 4, 5, 32), (6, 4, 5, 32)),
    ((2, 3, 4, 5, 32), (120, 32)),
]
for mc in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG):
    for i, (si, so) in enumerate(SHAPES):
        g = torch.Generator().manual_seed(i)
        t = torch.randn(si, generator=g) * torch.pow(2.0, torch.randint(-6, 7, si, generator=g).float())
        x = ttnn.from_torch(t, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)
        xin = ttnn.to_torch(x).float()
        try:
            y = ttnn.reshape(x, list(so))
        except Exception as ex:
            print(si, so, "STOCK ERR", str(ex)[:100])
            continue
        yo = ttnn.to_torch(y).float()
        same_addr = y.buffer_address() == x.buffer_address()
        exact = torch.equal(yo.view(torch.int32), xin.reshape(so).view(torch.int32))
        mod = model(xin, so)
        mexact = torch.equal(yo.reshape(mod.shape).view(torch.int32), mod.contiguous().view(torch.int32))
        nbad = (yo.reshape(mod.shape).view(torch.int32) != mod.contiguous().view(torch.int32)).sum().item()
        print(
            mc.buffer_type,
            si,
            so,
            y.dtype,
            y.layout,
            list(y.padded_shape),
            y.memory_config().memory_layout,
            "view" if same_addr else "copy",
            "exact_reshape" if exact else "requant",
            "model_ok" if mexact else f"model_bad {nbad}",
        )
ttnn.close_device(device)
