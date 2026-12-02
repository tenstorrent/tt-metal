import torch, ttnn
from ttnn.operations.g6_to_layout.g6_to_layout import g6_to_layout

orig = ttnn.ComputeConfigDescriptor
import os

W1 = {}


def mk(**kw):
    c = orig(**kw)
    c.bfp8_pack_precise = PREC[0]
    return c


PREC = [True]
dev = ttnn.open_device(device_id=0)
torch.manual_seed(2)
for s in [(1, 1, 64, 7040), (1, 1, 32, 7040), (1, 1, 32, 32 * 111), (1, 1, 32, 32 * 221), (1, 1, 64, 32 * 111)]:
    for special in [False]:
        x = torch.randn(s, dtype=torch.bfloat16) * 10
        if special:
            xi = x.view(torch.int16)
            xi |= 0x007F  # every mantissa all ones
        t = ttnn.from_torch(
            x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        PREC[0] = s[-1] > 32
        import sys

        sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]._PROGRAM_CACHE.clear()
        ttnn.ComputeConfigDescriptor = mk
        a = ttnn.to_torch(g6_to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)).float()
        ttnn.ComputeConfigDescriptor = orig
        b = ttnn.to_torch(ttnn.to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)).float()
        d = a != b
        tc = sorted(set((d.reshape(-1, s[-1]).nonzero()[:, 1] // 32).tolist()))
        tr = sorted(set((d.reshape(-1, s[-1]).nonzero()[:, 0] // 32).tolist()))
        print("V tiles cols", tc[:20], len(tc), "rows", tr)
        print(
            "V",
            s,
            "special" if special else "rand",
            "ndiff",
            int(d.sum()),
            "of",
            a.numel(),
            [
                (x.flatten()[i].item(), a.flatten()[i].item(), b.flatten()[i].item())
                for i in d.flatten().nonzero()[:3].flatten().tolist()
            ],
        )
ttnn.close_device(dev)
