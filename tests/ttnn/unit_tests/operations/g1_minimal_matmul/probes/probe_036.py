import torch, ttnn, sys
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul

dev = ttnn.open_device(device_id=0)
a = ttnn.from_torch(torch.randn(1, 512, 5120), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
b = ttnn.from_torch(torch.randn(5120, 8704), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=dev)
out = ttnn.allocate_tensor_on_device(
    ttnn.Shape([1, 512, 8704]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
)
geom, grid, blk, (gx, gy) = PD.plan(a, b, out, True, dev, "none", None, ttnn.MathFidelity.LoFi)
print("PLAN", grid, blk)
print("terms", PD.split_cost_terms(geom, grid, blk))
budget = PD.l1_cb_budget(dev, [a, b, out])
print(
    "budget",
    budget,
    "footprint",
    PD._footprint(
        geom, blk.block_m_tiles, blk.block_n_tiles, blk.block_k_tiles, blk.use_partials, blk.depth_weight, blk.depth_act
    ),
)
res = []
for g in PD.grid_candidates(geom, gx, gy):
    try:
        bl = PD.choose_blocking(geom, g, budget)
    except RuntimeError:
        continue
    res.append((PD.split_cost(geom, g, bl), g, bl, PD.split_cost_terms(geom, g, bl), PD.operand_mode(geom, g, bl)))
res.sort(key=lambda r: r[0])
for r in res[:12]:
    print(
        int(r[0]),
        r[1],
        "bk",
        r[2].block_k_tiles,
        r[2].block_m_tiles,
        r[2].block_n_tiles,
        "sb",
        r[2].sb_h,
        r[2].sb_w,
        "mode",
        r[4],
        [int(x) for x in r[3]],
    )
print("banks", geom.b_banks, geom.bank_home)
ttnn.close_device(dev)
