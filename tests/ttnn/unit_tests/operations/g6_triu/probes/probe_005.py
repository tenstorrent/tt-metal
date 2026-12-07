import torch, ttnn
from ttnn.operations.g6_triu import g6_triu

dev = ttnn.open_device(device_id=0)
x = torch.randn(1, 1, 96, 64) * 3
flat = x.view(-1)
for k, v in enumerate([float("nan"), float("-inf"), float("inf"), -0.0, 1e-40]):
    flat[k::8] = v
for dt in [ttnn.bfloat16, ttnn.float32]:
    for lay in [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
        t = ttnn.from_torch(x, dtype=dt, layout=lay, device=dev)
        xin = ttnn.to_torch(t)
        s = ttnn.to_torch(ttnn.triu(t, diagonal=-3))
        o = ttnn.to_torch(g6_triu(t, diagonal=-3))
        bits = torch.int16 if dt == ttnn.bfloat16 else torch.int32
        diff = s.view(bits) != o.view(bits)
        idx = diff.nonzero()[:8].tolist()
        print(
            "R",
            dt,
            lay,
            "ndiff",
            int(diff.sum()),
            "torch_vs_ours",
            torch.equal(torch.triu(xin, -3).view(bits), o.view(bits)),
        )
        for ii in idx:
            ii = tuple(ii)
            print(
                "R   at",
                ii,
                "in",
                hex(int(xin.view(bits)[ii]) & 0xFFFFFFFF),
                "stock",
                hex(int(s.view(bits)[ii]) & 0xFFFFFFFF),
                "ours",
                hex(int(o.view(bits)[ii]) & 0xFFFFFFFF),
                "kept?",
                ii[3] - ii[2] >= -3,
            )
