import torch, ttnn
from ttnn.operations.g1_matmul import g1_matmul_program_descriptor as pd

dev = ttnn.open_device(device_id=0)


def t(shape, dt, mc=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(torch.randn(shape), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)


cases = [
    ((1, 32, 512, 128), (1, 32, 128, 1024), ttnn.bfloat8_b, ttnn.L1_MEMORY_CONFIG),
    ((1, 19, 512, 128), (1, 19, 128, 1024), ttnn.bfloat8_b, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 32, 512, 128), (1, 32, 128, 1024), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 1, 512, 1024), (1, 1, 1024, 1024), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 1, 32, 2048), (1, 1, 2048, 1536), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 1, 64, 8192), (1, 1, 8192, 256), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 6, 64, 128), (1, 1, 128, 96), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 4, 64, 128), (1, 4, 128, 64), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 3, 64, 128), (1, 1, 128, 256), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 1, 32, 32), (1, 1, 32, 32), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 1, 2048, 256), (1, 1, 256, 512), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 1, 4096, 4096), (1, 1, 4096, 4096), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 1, 32768, 256), (1, 1, 256, 128), ttnn.bfloat8_b, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 32, 128, 256), (1, 1, 256, 1024), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 7, 300, 128), (1, 7, 128, 330), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
]
for a, b, dt, bmc in cases:
    A = t(a, dt)
    B = t(b, dt, bmc)
    O = ttnn.allocate_tensor_on_device(ttnn.Shape([*a[:-1], b[-1]]), dt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    geom, grid, blk, g = pd.plan(A, B, O, False, dev, ttnn.MathFidelity.LoFi)
    print(
        "SH",
        a,
        b,
        dt,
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
        ),
    )
ttnn.close_device(dev)
