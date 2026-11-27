import torch, ttnn
from ttnn.operations.g1_minimal_matmul_split.g1_minimal_matmul_split_program_descriptor import plan, regime

device = ttnn.open_device(device_id=0)
cases = {
    "single_tile": ((32, 32), (32, 96), 3, "none"),
    "multi_tile_2d": ((1, 512, 1024), (1024, 1536), 3, "none"),
    "small_m_stream": ((1, 256, 1536), (1536, 3072), 3, "none"),
    "small_m_stream_swiglu": ((1, 256, 1536), (1536, 3072), 3, "swiglu"),
    "m1_17chunks": ((1, 1, 2048), (2048, 2176), 17, "none"),
    "m1_17chunks_bias": ((1, 1, 2048), (2048, 2176), 17, "bias"),
    "tall_narrow": ((1, 1, 4096, 256), (256, 384), 3, "none"),
    "tall_narrow_bias": ((1, 1, 4096, 256), (256, 384), 3, "bias"),
    "multi_batch_ragged_m": ((2, 3, 100, 256), (256, 384), 2, "none"),
    "deep_k": ((1, 64, 8192), (8192, 256), 1, "none"),
    "wide_n": ((1, 1, 128, 256), (256, 8192), 4, "none"),
    "qkv_2304": ((1, 2304, 6144), (6144, 9216), 3, "none"),
    "qkv_256": ((1, 256, 6144), (6144, 9216), 3, "none"),
    "time_mod": ((1, 1, 6144), (6144, 52224), 17, "bias"),
    "vae": ((1, 1, 16384, 512), (512, 768), 3, "bias"),
}
for name, (a_s, b_s, ch, epi) in cases.items():
    a = ttnn.from_torch(
        torch.zeros(a_s),
        dtype=ttnn.float32 if name == "time_mod" else ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    b = ttnn.from_torch(torch.zeros(b_s), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    n_out = b_s[-1] // (2 if epi == "swiglu" else 1)
    outs = [
        ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(a_s[:-1]) + [n_out // ch]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
        for _ in range(ch)
    ]
    row = (
        ttnn.from_torch(torch.zeros(1, b_s[-1]), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        if epi == "bias"
        else None
    )
    g, grid, blk, _ = plan(a, b, outs, True, device, epilogue=epi, row=row, math_fidelity=ttnn.MathFidelity.HiFi2)
    print(
        "REG",
        name,
        regime(g, grid, blk),
        grid.placement,
        grid.grid_m,
        grid.grid_n,
        grid.core_m_tiles,
        grid.core_n_tiles,
        "blk",
        blk.block_m_tiles,
        blk.block_n_tiles,
        blk.block_k_tiles,
        blk.num_k_blocks,
        "xchg",
        g.xchg,
    )
ttnn.close_device(device)
