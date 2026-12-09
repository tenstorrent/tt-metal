import torch, ttnn

dev = ttnn.open_device(device_id=0)
torch.manual_seed(0)
for dt in (ttnn.bfloat8_b, ttnn.bfloat4_b):
    for xs, isz, dim in (((64, 128), (64, 96), -1), ((64, 128), (32, 128), 0), ((2, 64, 64), (2, 64, 64), 1)):
        x = torch.randn(xs) * torch.exp(torch.randn(xs) * 3)
        xt = ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
        xq = ttnn.to_torch(xt).float()
        idx = torch.randint(0, xs[dim], isz, dtype=torch.int64)
        it = ttnn.from_torch(idx.to(torch.int32), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=dev)
        try:
            r = ttnn.gather(xt, dim, it)
        except Exception as e:
            print("B", dt, xs, isz, dim, "ERR", str(e)[:100])
            continue
        rv = ttnn.to_torch(r).float()
        g = torch.gather(xq, dim, idx)
        requant = ttnn.to_torch(ttnn.from_torch(g, dtype=dt, layout=ttnn.TILE_LAYOUT)).float()
        g_bf16 = torch.gather(xq.to(torch.bfloat16), dim, idx).float()
        print(
            "B",
            dt,
            xs,
            isz,
            dim,
            r.dtype,
            "eq_gather_of_dequant",
            torch.equal(rv, g),
            "eq_requant_host",
            torch.equal(rv, requant),
            "maxdiff",
            (rv - g).abs().max().item(),
        )
ttnn.close_device(dev)
