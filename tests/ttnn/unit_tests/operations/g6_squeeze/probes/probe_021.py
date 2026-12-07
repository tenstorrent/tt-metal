import torch, ttnn
from ttnn.operations.g6_squeeze import g6_squeeze

dev = ttnn.open_device(device_id=0)
for shape, d in (((4, 1, 64), 1), ((1, 64, 1), 2), ((1, 2, 32, 64), 0)):
    t = torch.randn(shape)
    try:
        x = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, tile=ttnn.Tile((16, 32)))
    except Exception as e:
        print("K build fail", e)
        continue
    for name, f in (("stock", ttnn.squeeze), ("op", g6_squeeze)):
        try:
            o = f(x, d)
            print(
                "K",
                name,
                shape,
                tuple(o.shape),
                tuple(o.padded_shape),
                o.tile.tile_shape,
                torch.equal(ttnn.to_torch(o), torch.squeeze(t.to(torch.bfloat16), d)),
            )
        except Exception as e:
            print("K", name, shape, "RAISE", type(e).__name__, str(e).splitlines()[0][-100:])
ttnn.close_device(dev)
