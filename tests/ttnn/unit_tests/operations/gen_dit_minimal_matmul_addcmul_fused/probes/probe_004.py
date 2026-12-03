import torch, ttnn
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
    gen_dit_minimal_matmul_addcmul_fused_program_descriptor as pd,
)

device = ttnn.open_device(device_id=0)
to = lambda s: ttnn.allocate_tensor_on_device(
    ttnn.Shape(s), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
)
A = to([1, 4096, 4096])
B = to([4096, 4096])
R = to([1, 4096, 4096])
G = to([1, 1, 4096])
O = to([1, 4096, 4096])
geom, grid, blk, g = pd.plan(A, B, O, True, device, R, G, None, ttnn.MathFidelity.LoFi)
budget = pd.l1_cb_budget(device, [A, B, O, R, G])
print("budget", budget)
print(grid)
print(blk)
fp = pd._footprint(
    geom,
    blk.block_m_tiles,
    blk.block_n_tiles,
    blk.block_k_tiles,
    True,
    depth_weight=blk.depth_weight,
    depth_act=blk.depth_act,
    residual_rows=blk.residual_rows,
)
print("fp", fp, "staging", pd.staging_bytes(geom, blk) if blk.line_staging else 0)
print("terms", pd.split_cost_terms(geom, grid, blk))
print("mode", pd.operand_mode(geom, grid, blk), "prefetch", pd.r1a_prefetch(geom, grid, blk))
ttnn.close_device(device)
