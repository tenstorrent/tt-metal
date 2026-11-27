import torch, ttnn
from ttnn.operations.g1_matmul import g1_matmul_program_descriptor as pd

pd.OUT_SPLIT_MIN_SHARE = 0.0
dev = ttnn.open_device(device_id=0)


def t(shape, dt, mc=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(torch.randn(shape), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)


cases = [
    ((1, 7, 300, 128), (1, 7, 128, 320), ttnn.bfloat16, True),
    ((1, 4, 64, 1024), (1, 4, 1024, 64), ttnn.bfloat8_b, False),
    ((1, 4, 64, 1024), (1, 4, 1024, 64), ttnn.bfloat16, True),
    ((1, 2, 256, 2048), (1, 2, 2048, 256), ttnn.bfloat8_b, False),
    ((1, 8, 96, 512), (1, 8, 512, 96), ttnn.bfloat8_b, False),
    ((1, 19, 512, 128), (1, 19, 128, 1024), ttnn.bfloat8_b, False),
    ((1, 19, 512, 128), (1, 19, 128, 1024), ttnn.bfloat16, True),
    ((1, 32, 512, 128), (1, 32, 128, 1024), ttnn.bfloat16, False),
    ((1, 3, 300, 256), (1, 3, 256, 512), ttnn.bfloat16, True),
]
for a, b, dt, acc in cases:
    A = t(a, dt)
    B = t(b, dt)
    O = ttnn.allocate_tensor_on_device(ttnn.Shape([*a[:-1], b[-1]]), dt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    geom, grid, blk, g = pd.plan(A, B, O, acc, dev)
    print(
        "SH",
        a,
        b,
        dt,
        acc,
        "split_all=",
        pd.out_split_all(geom, grid, blk, O),
        "mode",
        pd.operand_mode(geom, grid, blk),
        (grid.grid_b, grid.grid_m, grid.grid_n, grid.placement),
        (
            blk.block_batches,
            blk.block_m_tiles,
            blk.block_n_tiles,
            blk.num_k_blocks,
            blk.act_resident,
            blk.weight_resident,
            blk.sb_h,
        ),
    )
ttnn.close_device(dev)
