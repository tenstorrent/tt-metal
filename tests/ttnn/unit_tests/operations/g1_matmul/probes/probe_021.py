import torch, ttnn
from ttnn.operations.g1_matmul import g1_matmul_program_descriptor as pd
from eval.golden_tests.g1_matmul.helpers import create_ttnn_input_tensor

device = ttnn.open_device(device_id=0)
BF8 = ttnn.bfloat8_b
L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG
for a, b, am, bm, om in [
    ((1, 32, 512, 128), (1, 32, 128, 1024), DRAM, L1, DRAM),
    ((1, 32, 128, 256), (1, 1, 256, 1024), L1, DRAM, L1),
]:
    A = create_ttnn_input_tensor(torch.randn(a), device, dtype=BF8, layout=ttnn.TILE_LAYOUT, memory_config=am)
    B = create_ttnn_input_tensor(torch.randn(b), device, dtype=BF8, layout=ttnn.TILE_LAYOUT, memory_config=bm)
    O = ttnn.allocate_tensor_on_device(ttnn.Shape([*a[:-1], b[-1]]), BF8, ttnn.TILE_LAYOUT, device, om)
    geom, grid, blk, x = pd.plan(A, B, O, False, device, math_fidelity=ttnn.MathFidelity.LoFi)
    print("GRID", grid)
    print("BLK", blk)
    print("X", x)
print("DRAM grid", device.dram_grid_size(), "compute grid", device.compute_with_storage_grid_size())
for i in range(8):
    try:
        print(
            "bank", i, device.dram_core_from_dram_channel(i) if hasattr(device, "dram_core_from_dram_channel") else ""
        )
    except Exception as e:
        print(e)
ttnn.close_device(device)
