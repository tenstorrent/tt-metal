import ttnn
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
    gen_dit_minimal_matmul_addcmul_fused_program_descriptor as pd,
)

device = ttnn.open_device(device_id=0)
al = lambda s: ttnn.allocate_tensor_on_device(
    ttnn.Shape(s), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
)
for m, k, n, f, full, bias, fp32 in [
    (1024, 2048, 2048, ttnn.MathFidelity.HiFi4, True, True, True),
    (4096, 4096, 4096, ttnn.MathFidelity.LoFi, False, False, True),
    (4096, 4096, 4096, ttnn.MathFidelity.LoFi, False, False, False),
    (2048, 6144, 3072, ttnn.MathFidelity.HiFi2, False, False, True),
    (2048, 3072, 1536, ttnn.MathFidelity.HiFi2, False, False, True),
    (4096, 12288, 4096, ttnn.MathFidelity.LoFi, False, False, True),
    (8192, 6144, 3072, ttnn.MathFidelity.HiFi2, False, False, True),
    (8192, 3072, 1536, ttnn.MathFidelity.HiFi2, False, False, True),
]:
    A = al([1, m, k])
    B = al([k, n])
    R = al([1, m, n])
    G = al([1, m, n] if full else [1, 1, n])
    O = al([1, m, n])
    Z = al([1, n]) if bias else None
    geom, grid, blk, _ = pd.plan(A, B, O, fp32, device, R, G, Z, f)
    t = pd.split_cost_terms(geom, grid, blk)
    print(
        f"R {m}x{k}x{n} ratio={t[2]/t[0]:.3f} a/b={grid.core_m_tiles/grid.core_n_tiles:.2f} split={pd.r1a_split(geom,grid,blk)}"
    )
ttnn.close_device(device)
