# ttnn.eq ... ttnn.le where binary_ng runs an FPU subtract followed by *z_tile: bfloat8_b and bfloat4_b pairs, mixed
# bfloat16 / block-float pairs (tensor-tensor), and bfloat8_b / bfloat4_b tensor-scalar. One JSON line per output with
# the sha256 of its bits.  cmp_bits_bf8.py <out.json>
import hashlib
import os
import json
import sys

import torch
import ttnn

gen = torch.Generator().manual_seed(77)
shape = (1, 1, 256, 1024) if os.environ.get("DRY_SHORT") == "1" else (1, 1, 1024, 1024)
PAIRS = [("bfloat8_b", "bfloat8_b"), ("bfloat4_b", "bfloat4_b"), ("bfloat16", "bfloat8_b"), ("bfloat8_b", "bfloat16"),
         ("bfloat16", "bfloat4_b"), ("bfloat8_b", "bfloat4_b")]
device = ttnn.open_device(device_id=0)
try:
    with open(sys.argv[1], "w") as f:
        a = torch.randn(shape, generator=gen)
        a.view(-1)[::5] = 0.0
        b = a.clone()
        b.view(-1)[1::3] = torch.randn(b.view(-1)[1::3].shape, generator=gen)
        for da, db in PAIRS:
            ta = ttnn.from_torch(a, dtype=getattr(ttnn, da), layout=ttnn.TILE_LAYOUT, device=device)
            tb = ttnn.from_torch(b, dtype=getattr(ttnn, db), layout=ttnn.TILE_LAYOUT, device=device)
            rhs_list = [("tensor", tb)] + ([("scalar0", 0.0), ("scalar0.25", 0.25)] if da == db else [])
            for op in ("eq", "ne", "gt", "ge", "lt", "le"):
                for rhs_name, rhs in rhs_list:
                    res = ttnn.to_torch(getattr(ttnn, op)(ta, rhs)).float()
                    bits = res.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                    rec = {"op": op, "a": da, "b": db if rhs_name == "tensor" else rhs_name, "n": bits.numel(),
                           "ones": int((res != 0).sum()), "sha": hashlib.sha256(bits.numpy().tobytes()).hexdigest()}
                    f.write(json.dumps(rec) + "\n")
                    print(op, da, rec["b"], rec["ones"], rec["sha"][:12], flush=True)
            ta.deallocate()
            tb.deallocate()
finally:
    ttnn.close_device(device)
