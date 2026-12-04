import torch, ttnn

dev = ttnn.open_device(device_id=0)
torch.manual_seed(0)
for i, o in [
    ((1, 16, 6, 256), (1, 1, 16, 1536)),
    ((16, 1, 64), (1, 1, 16, 64)),
    ((16, 1, 5120), (1, 1, 16, 5120)),
    ((1, 1, 16, 4608), (16, 1, 4608)),
    ((2, 48, 64), (3, 32, 64)),
    ((1, 185), (1, 1, 185, 1)),
    ((1, 4, 48), (1, 1, 4, 48)),
    ((1, 1, 64, 128), (1, 1, 128, 64)),
]:
    t = torch.randn(i) * torch.exp(torch.randn(i) * 3)
    x = ttnn.from_torch(t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    xin = ttnn.to_torch(x)
    y = ttnn.to_torch(ttnn.reshape(x, list(o)))
    exp = xin.reshape(o)
    print(
        "R",
        i,
        o,
        "lossless:",
        torch.equal(y.float(), exp.float()),
        "maxdiff",
        (y.float() - exp.float()).abs().max().item(),
        "facerow:",
        i[-1] % 16 == 0 and o[-1] % 16 == 0,
    )
ttnn.close_device(dev)
