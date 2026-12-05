import torch, ttnn
import ttnn.operations.g6_ones.g6_ones_program_descriptor as pd
from ttnn.operations.g6_ones import g6_ones

d = ttnn.open_device(device_id=0)
cfgs = [
    dict(BANK_MAJOR=True, SOURCE_PAGES=2, MIN_PAGES_PER_CORE=2, WRITE_CHUNK_BYTES=None),
    dict(BANK_MAJOR=True, SOURCE_PAGES=4, MIN_PAGES_PER_CORE=3, WRITE_CHUNK_BYTES=None, NUM_WRITERS=1),
    dict(BANK_MAJOR=True),
    dict(NUM_WRITERS=1),
    dict(MAX_BLOCK_PAGES=3, BANK_STAGGER=True),
]
base = {k: getattr(pd, k) for c in cfgs for k in c}
for c in cfgs:
    for k, v in base.items():
        setattr(pd, k, v)
    for k, v in c.items():
        setattr(pd, k, v)
    for shape, dt in [
        ((1, 1, 1, 5120), ttnn.float32),
        ((1, 512, 3072), ttnn.bfloat16),
        ((3, 97, 130), ttnn.bfloat16),
        ((1, 1, 1024), ttnn.uint32),
    ]:
        for lay in [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
            o = ttnn.to_torch(g6_ones(list(shape), dtype=dt, layout=lay, device=d))
            ok = bool((o == 1).all())
            if not ok:
                print("XX FAIL", c, shape, dt, lay)
    print("XX done", c)
ttnn.close_device(d)
