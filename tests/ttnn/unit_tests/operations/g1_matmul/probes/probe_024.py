import torch, ttnn
from eval.golden_tests.g1_matmul.helpers import create_ttnn_input_tensor
from ttnn.operations.g1_matmul import g1_matmul_program_descriptor as pd

dev = ttnn.open_device(device_id=0)
BF8 = ttnn.bfloat8_b
LOFI = ttnn.MathFidelity.LoFi
for name, (a_s, b_s, amc, bmc, omc) in {
    "w": ((1, 32, 128, 256), (1, 1, 256, 1024), ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
    "h": (
        (1, 32, 512, 128),
        (1, 32, 128, 1024),
        ttnn.DRAM_MEMORY_CONFIG,
        ttnn.L1_MEMORY_CONFIG,
        ttnn.DRAM_MEMORY_CONFIG,
    ),
}.items():
    A = create_ttnn_input_tensor(torch.randn(a_s), dev, dtype=BF8, layout=ttnn.TILE_LAYOUT, memory_config=amc)
    B = create_ttnn_input_tensor(torch.randn(b_s), dev, dtype=BF8, layout=ttnn.TILE_LAYOUT, memory_config=bmc)
    o = list(a_s[:-1]) + [b_s[-1]]
    O = ttnn.allocate_tensor_on_device(ttnn.Shape(o), BF8, ttnn.TILE_LAYOUT, dev, omc)
    geom, grid, blk, _ = pd.plan(A, B, O, False, dev, math_fidelity=LOFI)
    print("PLAN", name, "grid", grid)
    print("PLAN", name, "blk", blk)
    print("PLAN", name, "mode", pd.operand_mode(geom, grid, blk), "split_all", pd.out_split_all(geom, grid, blk, O))
ttnn.close_device(dev)
