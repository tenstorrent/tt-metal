import torch, ttnn
from ttnn.operations.g1_matmul import g1_matmul_program_descriptor as pd

dev = ttnn.open_device(device_id=0)
A = ttnn.from_torch(torch.randn(1, 32, 512, 128), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
B = ttnn.from_torch(
    torch.randn(1, 32, 128, 1024),
    dtype=ttnn.bfloat8_b,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.L1_MEMORY_CONFIG,
)
O = ttnn.allocate_tensor_on_device(
    ttnn.Shape([1, 32, 512, 1024]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
)
geom, grid, blk, g = pd.plan(A, B, O, False, dev, ttnn.MathFidelity.LoFi)
print("PLAN", g, grid, blk)
print("BANKS", pd._bank_run_banks(O), O.buffer_aligned_page_size(), ttnn.tile_size(ttnn.bfloat8_b))
ttnn.close_device(dev)
