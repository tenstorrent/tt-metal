import torch, ttnn
from ttnn.operations.g6_arange import g6_arange
from ttnn.operations.g6_arange.g6_arange import _dispatch

dev = ttnn.open_device(device_id=0)


def ref(s, e, st, dt):
    return (
        torch.arange(s, e, st, dtype=torch.float32)
        if dt == ttnn.float32
        else torch.arange(s, e, st, dtype=torch.int64).to(torch.uint32)
    )


cases = [
    (0, 64, 1, ttnn.float32, ttnn.TILE_LAYOUT),
    (0, 200000, 1, ttnn.float32, ttnn.TILE_LAYOUT),  # many units/core
    (-3, 5000000, 7, ttnn.float32, ttnn.TILE_LAYOUT),  # rounding
    (2**40, 2**40 + 3000000 * 3, 3, ttnn.float32, ttnn.TILE_LAYOUT),  # RNE large
    (0, 32 * 110 * 300 + 5, 1, ttnn.float32, ttnn.TILE_LAYOUT),  # >256 units/core -> depth 2, ragged
    (100, -50000, -3, ttnn.float32, ttnn.TILE_LAYOUT),
    (3, 32, 32, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
    (5, 100000, 3, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
    (0, 32 * 110 * 300 + 7, 1, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
]
for c in cases:
    s, e, st, dt, ly = c
    try:
        out = _dispatch(s, e, st, dt, ly, dev)
        a = ttnn.to_torch(out).reshape(-1).contiguous().view(torch.int32)
        r = ref(s, e, st, dt).contiguous().view(torch.int32)
        ok = a.numel() == r.numel() and torch.equal(a, r)
        print(("OK " if ok else "BAD"), c[:3], dt, ly, a.numel(), r.numel(), "" if ok else int((a != r).sum()))
    except Exception as ex:
        print("ERR", c[:3], ex)
ttnn.close_device(dev)
