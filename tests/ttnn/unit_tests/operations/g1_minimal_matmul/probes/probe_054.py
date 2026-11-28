import torch, ttnn, sys
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul_program_descriptor as pd

dev = ttnn.open_device(device_id=0)
for m, k, n in [(512, 5120, 8704), (512, 5120, 4160), (512, 4352, 5120)]:
    a = ttnn.from_torch(torch.zeros(1, m, k), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    b = ttnn.from_torch(torch.zeros(k, n), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=dev)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, m, n]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    geom, grid, blk, extra = pd.plan([a], b, out, True, dev, math_fidelity=ttnn.MathFidelity.LoFi)
    print((m, k, n))
    print(" grid", grid)
    print(" blk", blk)
    print(" extra", extra)
    print(" split", pd.r1a_split(geom, grid, blk), "mode", pd.operand_mode(geom, grid, blk))
ttnn.close_device(dev)
