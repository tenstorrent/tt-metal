import torch, ttnn
from ttnn.operations.g1_minimal_matmul import g1_minimal_matmul_program_descriptor as pd

dev = ttnn.open_device(device_id=0)
for a_shape, b_shape in [
    ((1, 512, 2048), (2048, 1024)),
    ((1, 200, 512), (512, 384)),
    ((2, 3, 64, 256), (256, 512)),
    ((3, 100, 256), (1, 1, 256, 192)),
    ((1, 64, 8192), (8192, 256)),
    ((1, 384, 4096), (4096, 1024)),
    ((1, 1, 32, 8192), (1, 1, 8192, 512)),
    ((2, 100, 256), (256, 512)),
]:
    for epi in ["silu", "bias+gelu", "bias+swiglu"]:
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
        print(
            "RES",
            a_shape,
            b_shape,
            epi,
            "mode",
            pd.operand_mode(geom, grid, blk),
            "split",
            pd.r1a_split(geom, grid, blk),
            "prefetch",
            pd.r1a_prefetch(geom, grid, blk),
            "xchg",
            geom.xchg,
            "ramp",
            pd.k_head_ramp(blk, pd.operand_mode(geom, grid, blk), epi),
            "nkb",
            blk.num_k_blocks,
        )
ttnn.close_device(dev)
