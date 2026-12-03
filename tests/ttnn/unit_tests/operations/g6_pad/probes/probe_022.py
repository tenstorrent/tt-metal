import torch, ttnn
from ttnn.operations.g6_pad import g6_pad

dev = ttnn.open_device(device_id=0)
nat = ttnn._ttnn.operations.data_movement.pad_force_native


def bits(t):
    return t.contiguous().view(torch.int16) if t.dtype == torch.bfloat16 else t.contiguous().view(torch.int32)


def tp(x, pairs, v):
    flat = []
    for lo, hi in reversed(pairs):
        flat += [lo, hi]
    return torch.nn.functional.pad(x, flat, value=v)


for dt, tdt, v, pairs, shape in [
    (ttnn.float32, torch.float32, 1.5, [(0, 0), (0, 0), (0, 30), (0, 30)], [1, 1, 45, 70]),
    (ttnn.float32, torch.float32, -7.3, [(0, 0), (0, 0), (0, 30), (0, 30)], [1, 1, 45, 70]),
    (ttnn.float32, torch.float32, 1.5, [(0, 1), (0, 0), (0, 0), (0, 0)], [2, 1, 64, 64]),
    (ttnn.float32, torch.float32, 2.3, [(0, 1), (0, 0), (0, 5), (0, 0)], [2, 3, 40, 50]),
    (ttnn.int32, torch.int32, -7, [(0, 0), (0, 0), (0, 30), (0, 30)], [1, 1, 45, 70]),
]:
    x = (torch.rand(shape) * 50).to(tdt)
    xt = ttnn.from_torch(x, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
    for ctl in ({"use_multicore": False}, {"use_multicore": False}, {}):
        n = ttnn.to_torch(nat(xt, pairs, v, **ctl))
        g = ttnn.to_torch(g6_pad(xt, pairs, v, **ctl))
        print(
            "B TILE",
            dt,
            v,
            shape,
            ctl,
            "g==nat bits",
            torch.equal(bits(n), bits(g)),
            "g==torch",
            torch.equal(g, tp(x, pairs, v).to(g.dtype)),
        )
# extension single core fp32 (output inside input tile grid)
x = torch.rand([1, 1, 40, 50])
xt = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
pairs = [(0, 0), (0, 0), (0, 10), (0, 0)]
n = ttnn.to_torch(nat(xt, pairs, 1.5, use_multicore=False))
xt2 = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
g = ttnn.to_torch(g6_pad(xt2, pairs, 1.5, use_multicore=False))
print("E ext single g==nat", torch.equal(bits(n), bits(g)), "nat==torch", torch.equal(n, tp(x, pairs, 1.5)))
ttnn.close_device(dev)
