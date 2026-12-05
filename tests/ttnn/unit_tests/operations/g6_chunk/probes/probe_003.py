import torch, ttnn
from ttnn.operations.g6_chunk import g6_chunk

dev = ttnn.open_device(device_id=0)
cases = [
    ((64, 96), 3, -1),
    ((64, 96), 2, 0),
    ((96, 64), 3, 0),
    ((5, 64, 96), 3, 0),
    ((5, 64, 96), 2, 1),
    ((3, 64, 190), 3, -1),
    ((2, 5, 64, 64), 4, 1),
    ((5, 2, 64, 64), 4, 0),
    ((2, 3, 100, 64), 2, 2),
    ((2, 3, 128, 70), 2, 2),
    ((1, 1, 32, 2560), 4, -1),
    ((1, 1, 32, 2560), 3, -1),
    ((7, 33, 65), 7, 0),
]
for shape, ch, dim in cases:
    torch.manual_seed(0)
    x = torch.randn(shape).to(torch.bfloat16)
    tx = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    try:
        out = g6_chunk(tx, ch, dim=dim)
    except Exception as e:
        print("REFUSED", shape, ch, dim, type(e).__name__, str(e)[:90])
        continue
    ref = torch.chunk(x, ch, dim)
    ok = len(out) == len(ref) and all(
        torch.equal(ttnn.to_torch(o).view(torch.int16), r.contiguous().view(torch.int16)) for o, r in zip(out, ref)
    )
    print("OK" if ok else "BAD", shape, ch, dim, len(ref))
ttnn.close_device(dev)
