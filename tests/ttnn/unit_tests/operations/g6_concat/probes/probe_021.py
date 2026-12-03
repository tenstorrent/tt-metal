import torch, ttnn
from ttnn.operations.g6_concat import g6_concat
from ttnn.operations.g6_concat import g6_concat_program_descriptor as pd

dev = ttnn.open_device(device_id=0)
shapes = [(3, 40, 1280), (2, 40, 1280)]
torch.manual_seed(0)
ti = [torch.randn(s) for s in shapes]
ins = [ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev) for t in ti]
exp = torch.cat(ti, 0)
for knobs in ({}, {"BANK_STAGGER": True}, {"BANK_STAGGER": True}, {"READ_TRIDS": 2}, {"BANK_STAGGER": True}):
    k = {"MAX_CORES": 7, **knobs}
    saved = {n: getattr(pd, n) for n in k}
    for n, v in k.items():
        setattr(pd, n, v)
    try:
        for rep in range(3):
            out = ttnn.to_torch(g6_concat(ins, 0))
            bad = out != exp
            rows = bad.any(-1).nonzero()[:5].tolist()
            print("P:", knobs, rep, bool(bad.any()), int(bad.sum()), rows)
    finally:
        for n, v in saved.items():
            setattr(pd, n, v)
