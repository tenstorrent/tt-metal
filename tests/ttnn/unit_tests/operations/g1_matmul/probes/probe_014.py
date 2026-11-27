import torch, ttnn
from ttnn.operations.g1_matmul import g1_matmul_program_descriptor as pd
from eval.golden_tests.g1_matmul.helpers import create_ttnn_input_tensor

dev = ttnn.open_device(device_id=0)
BF8 = ttnn.bfloat8_b
for name, am, bm, om in [
    ("w", ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
    ("wbf16dram", ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
]:
    A = create_ttnn_input_tensor(
        torch.randn(1, 32, 128, 256), dev, dtype=BF8, layout=ttnn.TILE_LAYOUT, memory_config=am
    )
    B = create_ttnn_input_tensor(
        torch.randn(1, 1, 256, 1024), dev, dtype=BF8, layout=ttnn.TILE_LAYOUT, memory_config=bm
    )
    O = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 32, 128, 1024]), BF8, ttnn.TILE_LAYOUT, dev, om)
    geom, grid, blk, gxy = pd.plan(A, B, O, False, dev, math_fidelity=ttnn.MathFidelity.LoFi)
    print("PLAN", name, gxy, grid)
    print("PLAN", blk)
    print(
        "MODE",
        pd.operand_mode(geom, grid, blk),
        "bmcast",
        pd.r1_b_mcast(geom, grid, blk),
        "inflight",
        pd.r1_a_inflight(geom, grid, blk),
        "split_all",
        pd.out_split_all(geom, grid, blk, O),
        "r1asplit",
        pd.r1a_split(geom, grid, blk),
    )
    print("COST", pd.split_cost_terms(geom, grid, blk))
    O.deallocate()
    A.deallocate()
    B.deallocate()
ttnn.close_device(dev)
