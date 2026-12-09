import torch, ttnn

dev = ttnn.open_device(device_id=0)
torch.manual_seed(1)
x = torch.randn(64, 128, dtype=torch.bfloat16)
for dim, hi in ((0, 64), (1, 128)):
    index = torch.randint(0, hi, (32, 128), dtype=torch.int64)
    index[0, 0] = 0x800000
    index[0, 1] = hi
    index[1, 5] = hi + 3
    index[2, 7] = 70000
    xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    for idt in (ttnn.uint32, ttnn.uint16):
        for L in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
            xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=L, device=dev)
            it = ttnn.from_torch(index.to(torch.int32), dtype=idt, layout=L, device=dev)
            r = ttnn.to_torch(ttnn.gather(xt, dim, it))
            ri = ttnn.to_torch(it)
            print(
                "V",
                dim,
                idt,
                L,
                [(int(ri[a, b]), float(r[a, b])) for a, b in ((0, 0), (0, 1), (1, 5), (2, 7))],
                "clampvals",
                [
                    float(x[min(int(ri[a, b]), hi - 1), b] if dim == 0 else x[a, min(int(ri[a, b]), hi - 1)])
                    for a, b in ((0, 0), (0, 1), (1, 5), (2, 7))
                ],
            )
ttnn.close_device(dev)
