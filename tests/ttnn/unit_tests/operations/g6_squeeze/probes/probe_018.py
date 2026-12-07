import torch, ttnn

dev = ttnn.open_device(device_id=0)
T = ttnn.TILE_LAYOUT
for dt in (ttnn.bfloat8_b, ttnn.bfloat4_b):
    for shape, d in (((2, 64, 1), 2), ((1, 3, 1, 1), None), ((40, 1, 96), 1), ((3, 50, 1), 2)):
        torch.manual_seed(0)
        t = torch.randn(shape) * torch.exp(torch.randn(shape) * 2)
        x = ttnn.from_torch(t, dtype=dt, layout=T, device=dev)
        xq = ttnn.to_torch(x)
        o = ttnn.squeeze(x, d) if d is not None else ttnn.squeeze(x)
        so = ttnn.to_torch(o)
        sq = torch.squeeze(xq, d) if d is not None else torch.squeeze(xq)
        host_rq = ttnn.to_torch(ttnn.from_torch(sq, dtype=dt, layout=T))
        dev_rq = ttnn.to_torch(
            ttnn.typecast(
                ttnn.typecast(ttnn.from_torch(sq, dtype=ttnn.float32, layout=T, device=dev), ttnn.bfloat16), dt
            )
        )
        dev_rq32 = ttnn.to_torch(ttnn.typecast(ttnn.from_torch(sq, dtype=ttnn.float32, layout=T, device=dev), dt))
        dev_rq16 = ttnn.to_torch(ttnn.typecast(ttnn.from_torch(sq, dtype=ttnn.bfloat16, layout=T, device=dev), dt))
        print(
            "Q",
            dt,
            shape,
            "stock==exact",
            torch.equal(so.float(), sq.float()),
            "stock==host_requant",
            torch.equal(so.float(), host_rq.float()),
            "==dev16->bfp",
            torch.equal(so.float(), dev_rq16.float()),
            "==dev32->bfp",
            torch.equal(so.float(), dev_rq32.float()),
            "maxdiff exact",
            (so.float() - sq.float()).abs().max().item(),
        )
ttnn.close_device(dev)
