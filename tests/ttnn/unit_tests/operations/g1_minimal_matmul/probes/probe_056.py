import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul_program_descriptor as pd
from eval.golden_tests.g1_minimal_matmul.feature_spec import LOOSE_CASES

dev = ttnn.open_device(device_id=0)
for i in [0, 4, 5, 6, 7, 11, 13, 14, 15, 17, 26, 30, 33]:
    c = LOOSE_CASES[i]
    a_shape, b_shape = c["inputs"][0], c["inputs"][1]
    if len(c["inputs"]) > 2:
        kp, ks = c["inputs"][2]
        a = [
            ttnn.from_torch(torch.zeros(*a_shape[:-1], kp), dtype=c["dtype"], layout=ttnn.TILE_LAYOUT, device=dev),
            ttnn.from_torch(torch.zeros(*a_shape[:-1], ks), dtype=c["dtype"], layout=ttnn.TILE_LAYOUT, device=dev),
        ]
    else:
        a = [ttnn.from_torch(torch.zeros(a_shape), dtype=c["dtype"], layout=ttnn.TILE_LAYOUT, device=dev)]
    b = ttnn.from_torch(torch.zeros(b_shape), dtype=c["weight_dtype"], layout=ttnn.TILE_LAYOUT, device=dev)
    n = b_shape[-1]
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(a_shape[:-1]) + [n]),
        c["extras"].get("output_dtype", c["dtype"]),
        ttnn.TILE_LAYOUT,
        dev,
        ttnn.DRAM_MEMORY_CONFIG,
    )
    geom, grid, blk, extra = pd.plan(a, b, out, True, dev, math_fidelity=c["extras"]["math_fidelity"])
    nb = (grid.core_m_tiles // blk.block_m_tiles) * (-(-grid.core_n_tiles // blk.block_n_tiles))
    print(
        f"L{i} mode={pd.operand_mode(geom, grid, blk)} split={pd.r1a_split(geom, grid, blk)} grid {grid.grid_m}x{grid.grid_n} core {grid.core_m_tiles}x{grid.core_n_tiles} {grid.placement} blk {blk.block_m_tiles}x{blk.block_n_tiles} bk={blk.block_k_tiles} nkb={blk.num_k_blocks} sb={blk.sb_h}x{blk.sb_w} blocks/core={nb} depth={blk.depth_act},{blk.depth_weight} prefetch={pd.r1a_prefetch(geom, grid, blk)} ramp={pd.k_head_ramp(blk, pd.operand_mode(geom, grid, blk), 'none', pd.r1a_split(geom, grid, blk))}"
    )
ttnn.close_device(dev)
