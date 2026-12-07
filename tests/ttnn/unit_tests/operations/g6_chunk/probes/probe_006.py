import torch, ttnn

dev = ttnn.open_device(device_id=0)


def desc(t):
    mc = t.memory_config()
    addr = t.buffer_address() if t.is_allocated() else None
    return f"shape={list(t.shape)} pad={list(t.padded_shape)} {t.dtype} {t.layout} addr={addr} mc={mc}"


def run(name, *a, **k):
    try:
        out = ttnn.chunk(*a, **k)
        x = a[0] if a else k["input_tensor"]
        print("OK", name, "n=", len(out), "in:", desc(x))
        for o in out:
            print("   ", desc(o))
        return out
    except Exception as e:
        print("ERR", name, type(e).__name__, str(e).splitlines()[0][:300] if str(e) else "")


def mk(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mc=ttnn.DRAM_MEMORY_CONFIG, tdt=torch.float32):
    n = 1
    for s in shape:
        n *= s
    t = torch.arange(n, dtype=tdt).reshape(shape)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=dev, memory_config=mc)


for shape in [(4, 3), (4, 5), (5, 3), (7, 9), (64, 64), (2, 3, 5)]:
    for lay in [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT]:
        x = mk(shape, ttnn.float32, lay)
        res = []
        for c in range(1, 8):
            try:
                res.append(len(ttnn.chunk(x, c, -len(shape) - 1)))
            except Exception as e:
                res.append("E")
        print("CNT", shape, lay, res)
x = mk((4, 3), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
run("input_tensor kw", input_tensor=x, chunks=2, dim=0)
run("tile zero vol", mk((0, 64)), 2, 0)
run("tile zero vol2", mk((64, 0)), 2, 0)
run("tile zero vol3", mk((2, 0, 64)), 2, 0)
run("rm zero dim chunk", mk((3, 0, 4), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), 2, 1)
run("fp32 tile nonal W", mk((64, 100), ttnn.float32), 3, -1)
run("fp32 tile nonal H", mk((100, 64), ttnn.float32), 3, -2)
run("bfp8 nonal H", mk((100, 64), ttnn.bfloat8_b), 3, -2)
run("bfp4 nonal W", mk((64, 100), ttnn.bfloat4_b), 3, -1)
run("bf16 tile nonal H r3", mk((2, 40, 64)), 2, 1)
run("int32 tile nonal", mk((64, 100), ttnn.int32, tdt=torch.int32), 3, -1)
run("uint8 tile", mk((64, 128), ttnn.uint8, tdt=torch.int32), 2, -1)
run("uint8 tile nonal", mk((64, 100), ttnn.uint8, tdt=torch.int32), 3, -1)
run("uint16 rm", mk((64, 100), ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, tdt=torch.int32), 3, -1)
run("bf16 rm 5d", mk((2, 3, 4, 4, 2), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT), 5, 3)
run("bf16 tile 5d d1", mk((2, 3, 4, 4, 2), ttnn.bfloat16), 2, 1)
run("rm cut batch", mk((2, 8, 6), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT), 3, 1)
ttnn.close_device(dev)
