import torch, ttnn
from ttnn.operations.gen_fill import gen_fill

vals = [
    -1e-40,
    1e-40,
    0.5,
    -0.5,
    -0.99,
    -1.0,
    -1.5,
    1.5,
    32767.9,
    32768.0,
    65535.9,
    65536.0,
    70000.0,
    -32768.0,
    -32769.0,
    -70000.0,
    2147483520.0,
    2147483648.0,
    -2147483648.0,
    -2147483904.0,
    4294967040.0,
    4294967295.0,
    4294967296.0,
    1e10,
    -1e10,
    3.4e38,
    -3.4e38,
    float("inf"),
    float("-inf"),
    float("nan"),
    -0.0,
]
dev = ttnn.open_device(device_id=0)


def run(f):
    try:
        t = ttnn.to_torch(f())
        return hex(t.flatten()[0].item() & 0xFFFFFFFF)
    except Exception as e:
        return "EXC:" + str(e).split("\n")[0][-90:]


for dt in [ttnn.int32, ttnn.uint32, ttnn.uint16]:
    for lay in [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
        x = ttnn.from_torch(torch.zeros(1, 1, 32, 64, dtype=torch.int32), dtype=dt, layout=lay, device=dev)
        for v in vals:
            s = run(lambda: ttnn.fill(x, v))
            g = run(lambda: gen_fill(x, v))
            print("ROW" if s == g else "DIFF", str(dt)[-6:], str(lay)[-4:], repr(v), "stock", s, "op", g)
ttnn.close_device(dev)
