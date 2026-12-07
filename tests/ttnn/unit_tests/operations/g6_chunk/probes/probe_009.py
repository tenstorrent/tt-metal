import torch, ttnn

dev = ttnn.open_device(device_id=0)


def run(name, x, c, d):
    try:
        out = ttnn.chunk(x, c, d)
        print("OK", name, [(list(o.shape), list(o.padded_shape), str(o.dtype).split(".")[-1]) for o in out])
    except Exception as e:
        print("ERR", name, type(e).__name__, str(e).splitlines()[0][:200])


def mk(shape, dtype):
    return ttnn.from_torch(torch.randn(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev)


for dt in [ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.uint8, ttnn.bfloat16]:
    run(f"{dt} r1 50/7", mk((50,), dt), 7, 0)
    run(f"{dt} r1 64/2", mk((64,), dt), 2, 0)
    run(f"{dt} r1 128/2", mk((128,), dt), 2, 0)
    run(f"{dt} r2 1x50/7", mk((1, 50), dt), 7, -1)
    run(f"{dt} r2 1x64/2", mk((1, 64), dt), 2, -1)
    run(f"{dt} r2 33x64/2 d0", mk((33, 64), dt), 2, 0)
    run(f"{dt} r2 64x96/3 d-1", mk((64, 96), dt), 3, -1)
    run(f"{dt} r3 2x40x64 c2 d0", mk((2, 40, 64), dt), 2, 0)
ttnn.close_device(dev)
