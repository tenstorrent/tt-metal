import torch, ttnn
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
    gen_dit_minimal_matmul_addcmul_fused_program_descriptor as pd,
)

device = ttnn.open_device(device_id=0)
try:
    for m, k, n in [
        (12288, 5120, 2560),
        (16384, 2560, 2560),
        (16384, 4096, 2560),
        (12288, 4096, 2560),
        (10240, 5120, 2560),
    ]:
        to = lambda s: ttnn.allocate_tensor_on_device(
            ttnn.Shape(s), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
        A, B, R, G, Z, O = to([m, k]), to([k, n]), to([m, n]), to([1, n]), to([1, n]), to([m, n])
        geom, g, blk, _ = pd.plan(A, B, O, True, device, R, G, Z, ttnn.MathFidelity.HiFi2)
        print(
            f"PLAN {m}x{k}x{n}: grid {g.grid_m}x{g.grid_n} core {g.core_m_tiles}x{g.core_n_tiles} blk {blk.block_m_tiles}x{blk.block_n_tiles}x{blk.block_k_tiles} rows {blk.rows_resident} out_depth {blk.out_depth} sb {blk.sb_h}x{blk.sb_w} split {pd.r1a_split(geom, g, blk)}"
        )
finally:
    ttnn.close_device(device)
