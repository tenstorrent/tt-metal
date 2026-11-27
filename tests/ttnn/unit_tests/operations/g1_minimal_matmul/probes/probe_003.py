import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul_program_descriptor as pd

dev = ttnn.open_device(device_id=0)


def plan(a_shape, b_shape, epi):
    a = ttnn.from_torch(torch.zeros(a_shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    b = ttnn.from_torch(torch.zeros(b_shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    row = (
        ttnn.from_torch(torch.zeros((1, b_shape[-1])), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        if "bias" in epi
        else None
    )
    n = b_shape[-1] // 2 if "swiglu" in epi else b_shape[-1]
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(a_shape[:-1]) + [n]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    geom, grid, blk, _ = pd.plan(a, b, out, True, dev, epilogue=epi, row=row, math_fidelity=ttnn.MathFidelity.HiFi2)
    mode = pd.operand_mode(geom, grid, blk)
    print(
        a_shape,
        b_shape,
        epi,
        "mode",
        mode,
        "split",
        pd.r1a_split(geom, grid, blk),
        "place",
        grid.placement,
        "xchg",
        geom.xchg,
        "res",
        blk.weight_resident,
        blk.act_resident,
        "r1e",
        pd.r1_b_mcast(geom, grid, blk),
        "blk",
        blk.block_m_tiles,
        blk.block_n_tiles,
        blk.block_k_tiles,
        blk.num_k_blocks,
        "sb",
        blk.sb_h,
        blk.sb_w,
        "kwx",
        blk.kwalk_expressible,
        "pass",
        blk.epilogue_pass,
        "grid",
        grid.grid_m,
        grid.grid_n,
    )


for s in [
    ((1, 512, 2048), (2048, 1024)),
    ((1, 200, 512), (512, 384)),
    ((2, 3, 64, 256), (256, 512)),
    ((1, 32, 4096), (4096, 2048)),
    ((1, 32, 1024), (1024, 2048)),
    ((1, 4096, 128), (128, 64)),
    ((1, 4096, 128), (128, 128)),
    ((1, 256, 256), (256, 256)),
    ((1, 1024, 256), (256, 512)),
    ((1, 2048, 128), (128, 1024)),
    ((32, 32), (32, 32)),
    ((1, 64, 8192), (8192, 256)),
    ((1, 256, 512), (512, 1024)),
    ((1, 128, 256), (256, 4096)),
]:
    for epi in ["silu", "bias+gelu", "bias+swiglu"]:
        try:
            plan(*s, epi)
        except Exception as e:
            print(s, epi, "ERR", e)
ttnn.close_device(dev)
