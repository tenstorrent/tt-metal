import torch, ttnn, time
import ttnn.operations.g1_minimal_matmul.g1_minimal_matmul_program_descriptor as PD

dev = ttnn.open_device(device_id=0)
for M, K, N in [(512, 5120, 8704), (512, 5120, 16384)]:
    a = ttnn.from_torch(torch.randn(1, M, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    b = ttnn.from_torch(torch.randn(K, N), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=dev)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, M, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    t = time.time()
    geom, grid, blk, (gx, gy) = PD.plan(a, b, out, True, dev, "none", None, ttnn.MathFidelity.LoFi)
    dt = time.time() - t
    print(
        "PLAN",
        (M, K, N),
        f"{dt*1000:.0f}ms",
        grid.placement,
        grid.grid_m,
        grid.grid_n,
        grid.core_m_tiles,
        grid.core_n_tiles,
        "bk",
        blk.block_k_tiles,
    )
    for z in grid.zones:
        print(
            "  Z",
            z.y0,
            z.n0,
            z.geom.tensor_n_tiles,
            z.grid,
            "bk",
            z.blk.block_k_tiles,
            "sb",
            z.blk.sb_h,
            z.blk.sb_w,
            "split",
            PD.r1a_split(z.geom, z.grid, z.blk),
            [int(x) for x in PD.zone_cost_terms(z)],
        )
    if grid.zones:
        print("  cost", int(PD.zones_cost(grid.zones)))
    for x in (a, b, out):
        x.deallocate()
ttnn.close_device(dev)
