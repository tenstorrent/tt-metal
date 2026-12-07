import torch, ttnn
from ttnn.operations.g6_split import g6_split

dev = ttnn.open_device(device_id=0)
for lay in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
    for mc in (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG):
        for shape in ([128, 64], [64, 128], [32, 64]):
            x = torch.arange(shape[0] * shape[1]).reshape(shape).bfloat16()
            xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=lay, device=dev, memory_config=mc)
            outs = g6_split(xt, 20, -1)
            res = [torch.equal(ttnn.to_torch(o), r) for o, r in zip(outs, torch.split(x, 20, -1))]
            print("R", lay, mc.buffer_type, shape, res, flush=True)
            if not all(res):
                k = res.index(False)
                got = ttnn.to_torch(outs[k])
                r = torch.split(x, 20, -1)[k]
                bad = (got != r).nonzero()
                print(
                    "R   first bad",
                    bad[:5].tolist(),
                    got[tuple(bad[0])].item(),
                    r[tuple(bad[0])].item(),
                    "nbad",
                    len(bad),
                )
ttnn.close_device(dev)
