import torch, ttnn, traceback
from ttnn.operations.gen_gather import gen_gather

dev = ttnn.open_device(device_id=0)


def case(xs, isz, dim, layout=ttnn.TILE_LAYOUT, dt=ttnn.bfloat16, idt=ttnn.uint32):
    torch.manual_seed(0)
    x = (
        torch.randn(xs).to(torch.bfloat16)
        if dt in (ttnn.bfloat16,)
        else (torch.randn(xs) if dt == ttnn.float32 else torch.randint(0, 1000, xs, dtype=torch.int32))
    )
    D = xs[dim] if len(xs) else 1
    idx = torch.randint(0, D, isz, dtype=torch.int64)
    ref = torch.gather(x, dim, idx) if len(xs) else x
    xt = ttnn.from_torch(x, dtype=dt, layout=layout, device=dev)
    it = ttnn.from_torch(idx.to(torch.int32), dtype=idt, layout=layout, device=dev)
    try:
        o = gen_gather(xt, dim, it)
        r = ttnn.to_torch(o)
        ok = torch.equal(r.to(ref.dtype), ref)
        print("C", xs, isz, dim, layout, dt, idt, "OK" if ok else "MISMATCH", list(o.shape), list(o.padded_shape))
    except Exception as e:
        print("C", xs, isz, dim, layout, dt, idt, "ERR", type(e).__name__, str(e)[:300])


case((1, 1, 32, 2048), (1, 1, 32, 64), -1)
case((1, 1, 32, 2048), (1, 1, 32, 64), -1, idt=ttnn.uint16)
case((32, 64, 128), (32, 64, 128), -1, idt=ttnn.uint16)
case((4, 4), (4, 4), 1)
case((4, 4), (4, 4), 0)
case((16, 16, 16), (16, 16, 16), 0)
case((2, 5, 40, 70), (2, 3, 33, 50), 1)
case((2, 5, 40, 70), (2, 3, 33, 50), 2)
case((2, 5, 40, 70), (2, 3, 33, 50), 3)
case((2, 5, 40, 70), (2, 3, 33, 50), 1, layout=ttnn.ROW_MAJOR_LAYOUT)
case((2, 5, 40, 70), (2, 3, 33, 50), 2, layout=ttnn.ROW_MAJOR_LAYOUT)
case((2, 5, 40, 70), (2, 3, 33, 50), 3, layout=ttnn.ROW_MAJOR_LAYOUT)
case((2, 5, 40, 70), (2, 3, 33, 50), 3, layout=ttnn.ROW_MAJOR_LAYOUT, dt=ttnn.float32, idt=ttnn.uint16)
case((2, 5, 40, 70), (2, 3, 33, 50), 0, dt=ttnn.float32, idt=ttnn.uint16)
case((1, 2, 128, 1, 768), (1, 2, 8, 1, 768), 2)
case((1, 1, 2, 8, 2, 768), (1, 1, 2, 8, 2, 128), -2)
case((), (), 0, layout=ttnn.ROW_MAJOR_LAYOUT)
case((), (), 0)
case((64,), (40,), 0, layout=ttnn.ROW_MAJOR_LAYOUT)
case((2, 32, 96), (2, 32, 32), -1, dt=ttnn.int32)
ttnn.close_device(dev)
