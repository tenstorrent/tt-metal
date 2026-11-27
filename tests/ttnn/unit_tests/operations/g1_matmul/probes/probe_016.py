import torch, ttnn
from ttnn.operations.g1_matmul import g1_matmul_program_descriptor as pd
from eval.golden_tests.g1_matmul.helpers import create_ttnn_input_tensor

dev = ttnn.open_device(device_id=0)
BF8 = ttnn.bfloat8_b
A = create_ttnn_input_tensor(
    torch.randn(1, 32, 128, 256), dev, dtype=BF8, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG
)
B = create_ttnn_input_tensor(
    torch.randn(1, 1, 256, 1024), dev, dtype=BF8, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
)
O = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 32, 128, 1024]), BF8, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
geom = pd._geometry(A, B, O, False, ttnn.MathFidelity.LoFi)
budget = pd.l1_cb_budget(dev, [A, B, O])
for g in pd.grid_candidates(geom, 11, 10):
    try:
        blk = pd.choose_blocking(geom, g, budget)
    except RuntimeError:
        continue
    t = pd.split_cost_terms(geom, g, blk)
    if g.grid_b * g.grid_m * g.grid_n < 60:
        continue
    print(
        f"C {g.grid_m}x{g.grid_n} {g.placement} cm={g.core_m_tiles} cn={g.core_n_tiles} mode={pd.operand_mode(geom,g,blk)} bm={blk.block_m_tiles} bn={blk.block_n_tiles} res={blk.weight_resident}/{blk.act_resident} | {pd.split_cost(geom,g,blk):.0f} | terms={[round(x) for x in t]}"
    )
ttnn.close_device(dev)
