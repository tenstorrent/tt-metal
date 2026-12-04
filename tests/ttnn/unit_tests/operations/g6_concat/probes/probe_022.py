import torch, ttnn
from ttnn.operations.g6_concat import g6_concat
from ttnn.operations.g6_concat import g6_concat_program_descriptor as pd

dev = ttnn.open_device(device_id=0)


def run(shapes, dim, dtype, layout, knobs, tdt):
    torch.manual_seed(0)
    ti = [torch.randn(s, dtype=torch.float32).to(tdt) for s in shapes]
    ins = [
        ttnn.from_torch(t, dtype=dtype, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG) for t in ti
    ]
    k = {"MAX_CORES": 7, **knobs}
    saved = {n: getattr(pd, n) for n in k}
    for n, v in k.items():
        setattr(pd, n, v)
    try:
        out = ttnn.to_torch(g6_concat(ins, dim)).to(tdt)
    finally:
        for n, v in saved.items():
            setattr(pd, n, v)
    exp = torch.cat(ti, dim)
    bad = out != exp
    return bad, out, exp


run([(2, 3, 64, 128), (5, 3, 64, 128)], 0, ttnn.bfloat16, ttnn.TILE_LAYOUT, {"BANK_STAGGER": True}, torch.bfloat16)
bad, out, exp = run(
    [(3, 40, 1280), (2, 40, 1280)], 0, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, {"BANK_STAGGER": True}, torch.float32
)
print("P: bad", int(bad.sum()), "rows", bad.reshape(200, 1280).any(1).nonzero().flatten().tolist()[:40])
r = bad.reshape(200, 1280).any(1).nonzero().flatten().tolist()
if r:
    row = bad.reshape(200, 1280)[r[0]]
    print("P: cols", row.nonzero().flatten().tolist()[:5], row.nonzero().flatten().tolist()[-3:], int(row.sum()))
    o = out.reshape(200, 1280)
    e = exp.reshape(200, 1280)
    print("P: sample", o[r[0], row.nonzero().flatten()[0]].item(), e[r[0], row.nonzero().flatten()[0]].item())
