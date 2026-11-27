import torch, ttnn
from ttnn.operations.g1_matmul import g1_matmul_program_descriptor as pd
from eval.golden_tests.g1_matmul.helpers import create_ttnn_input_tensor

device = ttnn.open_device(device_id=0)
BF8 = ttnn.bfloat8_b
A = create_ttnn_input_tensor(torch.randn(1, 32, 512, 128), device, dtype=BF8, layout=ttnn.TILE_LAYOUT)
B = create_ttnn_input_tensor(
    torch.randn(1, 32, 128, 1024), device, dtype=BF8, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG
)
O = ttnn.allocate_tensor_on_device(
    ttnn.Shape([1, 32, 512, 1024]), BF8, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
)
geom, grid, blk, x = pd.plan(A, B, O, False, device, math_fidelity=ttnn.MathFidelity.LoFi)
print("GEOM", geom)
print("GRID", grid)
print("BLK", blk)
print("X", x)
print("grid size", device.compute_with_storage_grid_size())
ttnn.close_device(device)
