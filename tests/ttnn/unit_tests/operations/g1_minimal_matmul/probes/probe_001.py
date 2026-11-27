import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul_program_descriptor as pd
from ttnn.operations.g1_minimal_matmul.g1_minimal_matmul import default_compute_kernel_config

dev = ttnn.open_device(device_id=0)
cases = [
    ((32, 32), (32, 32), "none"),
    ((1, 512, 2048), (2048, 1024), "none"),
    ((1, 200, 512), (512, 384), "none"),
    ((2, 3, 64, 256), (256, 512), "none"),
    ((3, 100, 256), (1, 1, 256, 192), "none"),
    ((1, 32, 4096), (4096, 2048), "none"),
    ((1, 4096, 128), (128, 64), "none"),
    ((1, 64, 8192), (8192, 256), "none"),
    ((1, 32, 1024), (1024, 2048), "swiglu"),
    ((1, 256, 512), (512, 1024), "swiglu"),
    ((1, 512, 5120), (5120, 8704), "none"),
    ((1, 4096, 1536), (1536, 5120), "none"),
]
for a_s, b_s, ep in cases:
    a = ttnn.from_torch(torch.zeros(a_s), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    wd = ttnn.bfloat4_b if a_s[-2] in (512, 4096) and a_s[-1] in (5120, 1536) else ttnn.bfloat16
    b = ttnn.from_torch(torch.zeros(b_s), dtype=wd, layout=ttnn.TILE_LAYOUT, device=dev)
    n = b_s[-1] // 2 if ep == "swiglu" else b_s[-1]
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(a_s[:-1]) + [n]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    geom, grid, blk, _ = pd.plan(a, b, out, True, dev, epilogue=ep, math_fidelity=ttnn.MathFidelity.HiFi4)
    mode = pd.operand_mode(geom, grid, blk)
    print(
        a_s,
        b_s,
        ep,
        "grid",
        (grid.grid_m, grid.grid_n, grid.placement),
        "core",
        (grid.core_m_tiles, grid.core_n_tiles),
        "blk",
        (blk.block_m_tiles, blk.block_n_tiles, blk.block_k_tiles, blk.num_k_blocks),
        "sb",
        (blk.sb_h, blk.sb_w),
        "mode",
        mode,
        "split",
        pd.r1a_split(geom, grid, blk),
        "r1e",
        pd.r1_b_mcast(geom, grid, blk),
        "xchg",
        geom.xchg,
        "res",
        (blk.weight_resident, blk.act_resident),
        "depth",
        (blk.depth_act, blk.depth_weight),
    )
ttnn.close_device(dev)
