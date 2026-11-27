import torch, ttnn, sys
import ttnn.operations.g1_minimal_matmul

pd = sys.modules["ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor"]
dev = ttnn.open_device(device_id=0)
for m, k, n, sw in [
    (512, 5120, 8704, False),
    (4096, 1536, 5120, False),
    (512, 1536, 5120, False),
    (1024, 1536, 5120, False),
    (2048, 128, 3072, False),
    (2048, 3072, 128, False),
]:
    a = ttnn.from_torch(torch.zeros(1, m, k), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    b = ttnn.from_torch(
        torch.zeros(k, n),
        dtype=ttnn.bfloat4_b if k != 128 and n != 128 else ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
    )
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, m, n]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    geom, grid, blk, g = pd.plan(a, b, out, True, dev, math_fidelity=ttnn.MathFidelity.LoFi)
    print(
        "PLAN",
        (m, k, n),
        grid,
        "mode",
        pd.operand_mode(geom, grid, blk),
        "split",
        pd.r1a_split(geom, grid, blk),
        (
            blk.block_m_tiles,
            blk.block_n_tiles,
            blk.block_k_tiles,
            blk.num_k_blocks,
            blk.sb_h,
            blk.sb_w,
            blk.depth_act,
            blk.depth_weight,
        ),
        "terms",
        [round(t / 1350) for t in pd.split_cost_terms(geom, grid, blk)],
    )
ttnn.close_device(dev)
