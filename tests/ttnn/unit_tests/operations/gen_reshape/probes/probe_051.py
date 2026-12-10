import torch, ttnn, math

device = ttnn.open_device(device_id=0)
torch.set_printoptions(linewidth=250)
for si, so in [((1, 6, 7), (1, 42)), ((1, 2, 24), (1, 1, 48))]:
    g = torch.Generator().manual_seed(3 if si == (1, 6, 7) else 0)
    t = torch.randn(si, generator=g) * torch.pow(2.0, torch.randint(-6, 7, si, generator=g).float())
    x = ttnn.from_torch(t, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=device)
    xin = ttnn.to_torch(x).float()
    y = ttnn.reshape(x, list(so))
    yo = ttnn.to_torch(y).float().reshape(-1)
    xr = xin.reshape(-1)
    for f in range(0, min(48, xr.numel()), 16):
        print("orig ", t.reshape(-1)[f : f + 16].tolist())
        print("in   ", xr[f : f + 16].tolist())
        print("stock", yo[f : f + 16].tolist())
    # also bf16 path
    xb = ttnn.typecast(x, ttnn.bfloat16)
    print("bf16 tc equal:", torch.equal(ttnn.to_torch(xb).float(), xin))
    z = ttnn.typecast(ttnn.reshape(xb, list(so)), ttnn.bfloat4_b)
    print("typecast path equal stock:", torch.equal(ttnn.to_torch(z).float().reshape(-1), yo))
    rt = (
        ttnn.to_torch(ttnn.from_torch(xin.reshape(so), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT))
        .float()
        .reshape(-1)
    )
    print("host from_torch path equal stock:", torch.equal(rt, yo), (rt != yo).sum().item())
ttnn.close_device(device)
