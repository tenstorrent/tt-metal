import torch, ttnn
from ttnn.operations.g6_squeeze import g6_squeeze

T = ttnn.TILE_LAYOUT
for shape, d in (((2, 64, 1), 2), ((40, 1, 96), 1)):
    t = torch.randn(shape)
    x = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=T)
    for name, fn in (("stock", ttnn.squeeze), ("op", g6_squeeze)):
        o = fn(x, d)
        print("H", name, shape, tuple(o.shape), tuple(o.padded_shape), o.storage_type())
        try:
            v = ttnn.to_torch(o)
            print("H  vals ok", torch.equal(v, torch.squeeze(t.to(torch.bfloat16), d)), v.flatten()[:4])
        except Exception as e:
            print("E  to_torch", str(e).splitlines()[0][-100:])
