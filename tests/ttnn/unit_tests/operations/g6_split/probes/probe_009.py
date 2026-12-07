import torch, ttnn
from ttnn.operations.g6_split import g6_split

dev = ttnn.open_device(device_id=0)
for lay in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
    for shape in ([128, 64], [128, 64], [64, 128]):
        torch.manual_seed(shape[0])
        x = torch.randn(shape).bfloat16()
        xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=lay, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        st = ttnn.split(xt, 20, -1)
        outs = g6_split(xt, 20, -1)
        ref = torch.split(x, 20, -1)
        print(
            "R",
            lay,
            shape,
            "ours",
            [torch.equal(ttnn.to_torch(o), r) for o, r in zip(outs, ref)],
            "stock",
            [torch.equal(ttnn.to_torch(o), r) for o, r in zip(st, ref)],
            flush=True,
        )
ttnn.close_device(dev)
