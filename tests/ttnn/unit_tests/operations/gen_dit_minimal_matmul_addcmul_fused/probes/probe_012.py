import torch, ttnn
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
    gen_dit_minimal_matmul_addcmul_fused_program_descriptor as pd,
)

dev = ttnn.open_device(device_id=0)
to = lambda shape: ttnn.from_torch(torch.zeros(shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
A = to((1, 4096, 4096))
B = to((4096, 4096))
R = to((1, 4096, 4096))
G = to((1, 1, 4096))
O = to((1, 4096, 4096))
geom, grid, blk, _ = pd.plan(A, B, O, True, dev, R, G, None, ttnn.MathFidelity.LoFi)
budget = pd.l1_cb_budget(dev, [A, B, O, R, G])
fp = pd._footprint(geom, blk.block_m_tiles, blk.block_n_tiles, blk.block_k_tiles, residual_rows=blk.rows_resident)
print(
    "BUDGET",
    budget,
    "footprint",
    fp,
    "staging",
    pd.staging_bytes(geom, blk),
    "slack",
    budget - fp - pd.staging_bytes(geom, blk),
)
print("FP blk", blk)
ttnn.close_device(dev)
