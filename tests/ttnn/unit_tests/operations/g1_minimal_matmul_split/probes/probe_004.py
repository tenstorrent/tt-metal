import ttnn, torch
from ttnn.operations.g1_minimal_matmul_split.g1_minimal_matmul_split_program_descriptor import (
    plan,
    regime,
    split_cost_terms,
)

dev = ttnn.open_device(device_id=0)
for a_shape, n in (((1, 2304, 6144), 9216), ((1, 256, 6144), 9216), ((1, 1, 16384, 512), 768)):
    k = a_shape[-1]
    a = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(a_shape)), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    b = ttnn.allocate_tensor_on_device(
        ttnn.Shape([k, n]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    outs = [
        ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(a_shape[:-1]) + [n // 3]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
        )
        for _ in range(3)
    ]
    g, gr, blk, gxy = plan(a, b, outs, True, dev, math_fidelity=ttnn.MathFidelity.HiFi2)
    print(
        "P",
        a_shape,
        n,
        regime(g, gr, blk),
        gr,
        "blk",
        blk.block_m_tiles,
        blk.block_n_tiles,
        blk.block_k_tiles,
        blk.num_k_blocks,
        "sb",
        blk.sb_h,
        blk.sb_w,
        "depth",
        blk.depth_act,
        blk.depth_weight,
        "terms(cyc)",
        [int(x) for x in split_cost_terms(g, gr, blk)],
    )
ttnn.close_device(dev)
