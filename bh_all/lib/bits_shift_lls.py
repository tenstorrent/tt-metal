# ttnn.logical_left_shift outputs for int32 / uint32 / uint16, saved as raw bits, plus a same-run check against
# ttnn.bitwise_left_shift.   lls_bits.py <out.pt>
import sys

import torch
import ttnn

gen = torch.Generator().manual_seed(7)
amounts = torch.tensor([0, 1, 5, 15, 16, 31, 32, 33, 63, 100, -1, -5, -32, 2**31 - 1], dtype=torch.int64)
device = ttnn.open_device(device_id=0)
out = {}
try:
    for name, dtype, lo, hi in (("int32", ttnn.int32, -(2**31), 2**31), ("uint32", ttnn.uint32, 0, 2**32), ("uint16", ttnn.uint16, 0, 2**16)):
        a = torch.randint(lo, hi, (1, 1, 256, 256), dtype=torch.int64, generator=gen)
        b = amounts[torch.randint(0, len(amounts), (1, 1, 256, 256), generator=gen)]
        if name == "uint16":
            b = b.clamp(0, 2**16 - 1)
        elif name == "uint32":
            b = b & 0xFFFFFFFF
        ta = ttnn.from_torch(a.to(torch.int32), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
        tb = ttnn.from_torch(b.to(torch.int32), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
        lls = ttnn.to_torch(ttnn.logical_left_shift(ta, tb)).to(torch.int64) & 0xFFFFFFFF
        bls = ttnn.to_torch(ttnn.bitwise_left_shift(ta, tb)).to(torch.int64) & 0xFFFFFFFF
        out[name] = lls.flatten()
        print(f"{name}: words={lls.numel()} logical==bitwise: {bool(torch.equal(lls, bls))}")
finally:
    ttnn.close_device(device)
torch.save(out, sys.argv[1])
