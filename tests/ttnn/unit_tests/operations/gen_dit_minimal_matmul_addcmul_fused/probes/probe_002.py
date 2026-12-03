import torch, ttnn
from dataclasses import replace
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
    gen_dit_minimal_matmul_addcmul_fused_program_descriptor as pd,
)

dev = ttnn.open_device(device_id=0)


def t(shape, dtype=ttnn.bfloat16):
    return ttnn.from_torch(torch.zeros(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev)


A = t((16384, 5120))
B = t((5120, 2560))
R = t((16384, 2560))
G = t((1, 2560))
Z = t((1, 2560))
out = t((16384, 2560))
geom = pd._geometry(A, B, out, True, R, G, Z, ttnn.MathFidelity.HiFi2)
budget = pd.l1_cb_budget(dev, [A, B, out, R, G, Z])
geom = replace(geom, price_trailing_output=True)
print("P budget", budget)
grid, blk = pd.choose_split(geom, 11, 10, budget)
print("P chosen", grid, blk)
for bm in [4, 6, 8, 12, 16, 24]:
    for bn in [4, 8]:
        fp = pd._footprint(geom, bm, bn, 8)
        try:
            b = pd._make_blocking(geom, bm, bn, pd._block_k_max(geom, bm, bn, budget))
            c = [round(x / 1350) for x in pd.split_cost_terms(geom, grid, b)]
        except Exception as e:
            b = None
            c = str(e)
        print(
            "P bm",
            bm,
            "bn",
            bn,
            "fp@bk8",
            fp,
            "fits",
            fp <= budget,
            "bk",
            b and b.block_k_tiles,
            "sb",
            b and (b.sb_h, b.sb_w),
            "cost_us",
            c,
        )
ttnn.close_device(dev)
