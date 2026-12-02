import torch, ttnn
from ttnn.operations.g6_to_layout.g6_to_layout import g6_to_layout
import sys, importlib

M = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]
dev = ttnn.open_device(device_id=0)
orig = ttnn.ComputeConfigDescriptor


def variant(precise, fp32):
    def mk(**kw):
        c = orig(**kw)
        c.bfp8_pack_precise = precise
        c.fp32_dest_acc_en = fp32
        return c

    return mk


torch.manual_seed(1)
shapes = [(1, 1, 1, 256), (1, 1, 32, 256), (1, 2, 70, 208)]
xs = {s: torch.randn(s, dtype=torch.bfloat16) * 10 for s in shapes}
# include all-ones mantissa values
x = xs[(1, 1, 32, 256)].view(torch.int16)
x[0, 0, 0, :64] = x[0, 0, 0, :64] | 0x007F
for precise in [False, True]:
    for fp32 in [False, True]:
        ttnn.ComputeConfigDescriptor = variant(precise, fp32)
        M._PROGRAM_CACHE.clear()
        for s in shapes:
            for rep in range(2):
                t = ttnn.from_torch(
                    xs[s],
                    dtype=ttnn.bfloat16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=dev,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                try:
                    a = ttnn.to_torch(g6_to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b))
                except Exception as e:
                    print("V", precise, fp32, s, "ERR", str(e)[:200])
                    break
                ttnn.ComputeConfigDescriptor = orig
                b = ttnn.to_torch(ttnn.to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b))
                ttnn.ComputeConfigDescriptor = variant(precise, fp32)
                print(
                    "V precise", precise, "fp32", fp32, s, "ndiff", int((a.float() != b.float()).sum()), "of", a.numel()
                )
ttnn.close_device(dev)
