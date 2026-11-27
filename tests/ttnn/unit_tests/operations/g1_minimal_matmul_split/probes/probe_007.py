import torch, ttnn
from ttnn.operations.g1_minimal_matmul_split import g1_minimal_matmul_split_program_descriptor as pd

dev = ttnn.open_device(device_id=0)
a = ttnn.allocate_tensor_on_device(
    ttnn.Shape([1, 2304, 6144]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
)
b = ttnn.allocate_tensor_on_device(
    ttnn.Shape([6144, 9216]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
)
outs = [
    ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 2304, 3072]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    for _ in range(3)
]
geom, grid, blk, gxy = pd.plan(a, b, outs, True, dev, math_fidelity=ttnn.MathFidelity.HiFi2)
print("GEOM", geom)
print("GRID", grid)
print("BLK", blk)
print(
    "REGIME",
    pd.regime(geom, grid, blk),
    "mode",
    pd.operand_mode(geom, grid, blk),
    "split",
    pd.r1a_split(geom, grid, blk),
    "prefetch",
    pd.r1a_prefetch(geom, grid, blk),
)
print("TERMS", pd.split_cost_terms(geom, grid, blk))
budget = pd.l1_cb_budget(dev, [a, b, *outs])
print(
    "BUDGET",
    budget,
    "FOOT",
    pd._footprint(geom, blk.block_m_tiles, blk.block_n_tiles, blk.block_k_tiles, True, blk.depth_weight, blk.depth_act),
)
print("ramp", pd.k_head_ramp(blk, 1, "none"))
cands = pd.grid_candidates(geom, *gxy)
rows = []
for g in cands:
    if pd.grid_work(g) > 260:
        continue
    try:
        bl = pd.choose_blocking(geom, g, budget)
    except RuntimeError:
        continue
    rows.append(
        (
            pd.split_cost(geom, g, bl),
            g,
            bl.block_m_tiles,
            bl.block_n_tiles,
            bl.block_k_tiles,
            bl.sb_h,
            bl.sb_w,
            pd.operand_mode(geom, g, bl),
            [int(x) for x in pd.split_cost_terms(geom, g, bl)],
        )
    )
for r in sorted(rows, key=lambda r: r[0])[:15]:
    print("CAND", r)
ttnn.close_device(dev)
