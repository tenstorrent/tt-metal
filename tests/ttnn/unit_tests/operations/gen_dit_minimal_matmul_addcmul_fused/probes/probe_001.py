import torch, ttnn
from ttnn.operations.gen_dit_minimal_matmul_addcmul_fused import (
    gen_dit_minimal_matmul_addcmul_fused_program_descriptor as pd,
)

dev = ttnn.open_device(device_id=0)


def t(shape, dtype=ttnn.bfloat16):
    return ttnn.from_torch(torch.zeros(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev)


cases = {
    "qwen_wo_4096": ((4096, 4096), (4096, 4096), (1, 4096), ttnn.bfloat16, ttnn.MathFidelity.LoFi),
    "flux_prompt_256x3072": ((256, 3072), (3072, 3072), (1, 3072), ttnn.bfloat16, ttnn.MathFidelity.HiFi2),
    "flux_img_4096x3072": ((4096, 3072), (3072, 3072), (1, 3072), ttnn.bfloat16, ttnn.MathFidelity.HiFi2),
    "mlp_down_4096x12288x3072": ((4096, 12288), (12288, 3072), (1, 3072), ttnn.bfloat8_b, ttnn.MathFidelity.HiFi2),
    "tall_narrow_32768x256x64": ((32768, 256), (256, 64), (1, 64), ttnn.bfloat16, ttnn.MathFidelity.HiFi2),
    "out_heavy_4096x1536x5120": ((4096, 1536), (1536, 5120), (1, 5120), ttnn.bfloat4_b, ttnn.MathFidelity.LoFi),
    "acc_512x2048x512": ((512, 2048), (2048, 512), (1, 512), ttnn.bfloat16, ttnn.MathFidelity.HiFi2),
    "acc_256x1024x384_full": ((256, 1024), (1024, 384), (256, 384), ttnn.bfloat16, ttnn.MathFidelity.HiFi4),
    "acc_512x4096x1024": ((512, 4096), (4096, 1024), (1, 1024), ttnn.bfloat16, ttnn.MathFidelity.HiFi2),
    "wan_1024x640x320": ((1024, 640), (640, 320), (1, 320), ttnn.bfloat16, ttnn.MathFidelity.HiFi2),
}
for name, (a, b, g, wd, fid) in cases.items():
    A = t(a)
    B = t(b, wd)
    R = t((a[0], b[1]), wd)
    G = t(g)
    out = t((a[0], b[1]))
    geom, grid, blk, _ = pd.plan(A, B, out, True, dev, R, G, None, fid)
    mode = pd.operand_mode(geom, grid, blk)
    tags = [
        n
        for n, f in (
            ("R1a", mode == 1),
            ("R1b", mode == 2),
            ("split", pd.r1a_split(geom, grid, blk)),
            ("prefetch", pd.r1a_prefetch(geom, grid, blk)),
            ("R1e", pd.r1_b_mcast(geom, grid, blk)),
            ("R1g", blk.r1g),
            ("bank", grid.placement == "bank"),
        )
        if f
    ]
    print(
        f"PLAN {name}: grid {grid.grid_m}x{grid.grid_n} {grid.placement} core {grid.core_m_tiles}x{grid.core_n_tiles} blk {blk.block_m_tiles}x{blk.block_n_tiles}x{blk.block_k_tiles} nkb {blk.num_k_blocks} sb {blk.sb_h}x{blk.sb_w} rows {blk.rows_resident} wres {blk.weight_resident} ares {blk.act_resident} {tags} cost {[round(x/1350) for x in pd.split_cost_terms(geom,grid,blk)]}us"
    )
    for x in (A, B, R, G, out):
        ttnn.deallocate(x)
ttnn.close_device(dev)
