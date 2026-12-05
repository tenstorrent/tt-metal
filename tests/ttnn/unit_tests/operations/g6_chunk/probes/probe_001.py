import torch, ttnn
from ttnn.operations.g6_chunk import g6_chunk

dev = ttnn.open_device(device_id=0)
cases = [
    ((64, 96), 3, -1),
    ((128, 64), 2, 0),
    ((96, 64), 5, 0),
    ((3, 64, 128), 2, 0),
    ((3, 64, 128), 2, 1),
    ((4, 3, 64, 96), 3, 0),
    ((4, 3, 64, 96), 2, 1),
    ((2, 3, 64, 190), 3, -1),
    ((5, 2, 70, 64), 4, 0),
    ((2, 2, 96, 64), 3, -2),
]
for shape, ch, dim in cases:
    try:
        x = torch.randn(shape).to(torch.bfloat16)
        t = ttnn.from_torch(
            x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        out = g6_chunk(t, ch, dim=dim)
        ref = torch.chunk(x, ch, dim)
        ok = len(out) == len(ref) and all(
            torch.equal(ttnn.to_torch(o).view(torch.int16), r.contiguous().view(torch.int16)) for o, r in zip(out, ref)
        )
        print(("OK " if ok else "BAD ") + str((shape, ch, dim)))
    except Exception as e:
        print("ERR", (shape, ch, dim), repr(e)[:200])
ttnn.close_device(dev)
