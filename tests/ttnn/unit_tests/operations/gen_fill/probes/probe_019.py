import torch, ttnn
from ttnn.operations.gen_fill import gen_fill

dev = ttnn.open_device(device_id=0)


def run(f):
    try:
        t = ttnn.to_torch(f())
        return hex(t.flatten()[0].item() & 0xFFFFFFFF)
    except Exception as e:
        return "EXC:" + type(e).__name__ + ":" + str(e).split("\n")[0][-60:]


x = ttnn.from_torch(
    torch.zeros(1, 1, 32, 64, dtype=torch.int32), dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=dev
)
for v in [
    -1,
    -32768,
    -32769,
    65535,
    65536,
    float("inf"),
    float("-inf"),
    float("nan"),
    -0.0,
    65535.999999,
    65535.996,
    -0.9999999999,
    2.0**31,
    2.0**63,
    1e19,
    -(2.0**63),
]:
    s = run(lambda: ttnn.fill(x, v))
    g = run(lambda: gen_fill(x, v))
    print("ROW" if s == g else "DIFF", repr(v), "stock", s, "op", g)
x = ttnn.from_torch(
    torch.zeros(1, 1, 32, 64, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=dev
)
for v in [
    2.0**62,
    2.0**63,
    -(2.0**63),
    2.0**64,
    -(2.0**64),
    1e19,
    -1e19,
    4294967296.0 * 3 + 0.0,
    2.0**40 + 2.0**17,
    -(2.0**40 + 2.0**17),
    8589934591.0,
    -4294967296.0,
]:
    s = run(lambda: ttnn.fill(x, v))
    g = run(lambda: gen_fill(x, v))
    print("ROW" if s == g else "DIFF", "u32", repr(v), "stock", s, "op", g)
try:
    ttnn.fill(
        ttnn.from_torch(
            torch.zeros(1, 1, 32, 64, dtype=torch.int32), dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=dev
        ),
        -1.0,
    )
except Exception as e:
    print("MSG", type(e).__mro__, repr(str(e)[:600]))
ttnn.close_device(dev)
