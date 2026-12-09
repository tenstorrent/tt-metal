import torch, ttnn

dev = ttnn.open_device(device_id=0)
L1 = ttnn.L1_MEMORY_CONFIG
H, W, B = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)
grid = dev.compute_with_storage_grid_size()
R, C = ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR


def sh(ml, shape, crs, orient=R, bt=ttnn.BufferType.L1):
    return ttnn.MemoryConfig(ml, bt, ttnn.ShardSpec(crs, shape, orient))


def run(name, xs, ish, layout, xmc, imc, omc, dt=ttnn.bfloat16, idt=ttnn.uint32, dim=-1):
    try:
        x = ttnn.from_torch(
            torch.randn(xs).to(torch.float32 if dt == ttnn.float32 else torch.bfloat16),
            dtype=dt,
            layout=layout,
            device=dev,
            memory_config=xmc,
        )
        i = ttnn.from_torch(torch.randint(0, xs[dim], ish), dtype=idt, layout=layout, device=dev, memory_config=imc)
        o = ttnn.gather(x, dim, index=i, memory_config=omc)
        print("CASE", name, o.memory_config(), tuple(o.padded_shape))
    except Exception as e:
        print("CASE", name, "ERR", str(e).splitlines()[0][:200])


c4 = ttnn.num_cores_to_corerangeset(4, grid, True)
c4c = ttnn.num_cores_to_corerangeset(4, grid, False)
for o, on in ((R, "R"), (C, "C")):
    for ml, n in ((H, "h"), (W, "w"), (B, "b")):
        run(
            f"tileHin_{on}_{n}",
            (1, 1, 128, 128),
            (1, 1, 128, 64),
            ttnn.TILE_LAYOUT,
            sh(H, (32, 128), c4, o),
            sh(H, (32, 64), c4, o),
            ttnn.MemoryConfig(ml, ttnn.BufferType.L1),
        )
        run(
            f"tileHin1024_{on}_{n}",
            (1, 1, 1024, 256),
            (1, 1, 1024, 256),
            ttnn.TILE_LAYOUT,
            sh(H, (256, 256), c4, o),
            sh(H, (256, 256), c4, o),
            ttnn.MemoryConfig(ml, ttnn.BufferType.L1),
        )
        run(
            f"tileXonly_{on}_{n}",
            (1, 1, 1024, 256),
            (1, 1, 1024, 256),
            ttnn.TILE_LAYOUT,
            sh(H, (256, 256), c4, o),
            L1,
            ttnn.MemoryConfig(ml, ttnn.BufferType.L1),
        )
    run(
        f"tileBin_{on}_b",
        (1, 1, 128, 128),
        (1, 1, 128, 128),
        ttnn.TILE_LAYOUT,
        L1,
        sh(B, (64, 64), ttnn.CoreRangeSet([ttnn.CoreRange((0, 0), (1, 1))]), o),
        ttnn.MemoryConfig(B, ttnn.BufferType.L1),
    )
    run(
        f"tileWin_{on}_w",
        (1, 1, 128, 128),
        (1, 1, 128, 128),
        ttnn.TILE_LAYOUT,
        L1,
        sh(W, (128, 32), c4, o),
        ttnn.MemoryConfig(W, ttnn.BufferType.L1),
    )
    # index H sharded, x W sharded diff orient
run(
    "mix_xC_iR",
    (1, 1, 128, 128),
    (1, 1, 128, 128),
    ttnn.TILE_LAYOUT,
    sh(H, (32, 128), c4c, C),
    sh(H, (32, 128), c4, R),
    ttnn.MemoryConfig(W, ttnn.BufferType.L1),
)
run(
    "mix_xR_iC",
    (1, 1, 128, 128),
    (1, 1, 128, 128),
    ttnn.TILE_LAYOUT,
    sh(H, (32, 128), c4, R),
    sh(H, (32, 128), c4c, C),
    ttnn.MemoryConfig(W, ttnn.BufferType.L1),
)
run(
    "rm100x50_w",
    (1, 1, 100, 64),
    (1, 1, 100, 50),
    ttnn.ROW_MAJOR_LAYOUT,
    L1,
    L1,
    ttnn.MemoryConfig(W, ttnn.BufferType.L1),
)
run(
    "rm100x64_w",
    (1, 1, 100, 64),
    (1, 1, 100, 64),
    ttnn.ROW_MAJOR_LAYOUT,
    L1,
    L1,
    ttnn.MemoryConfig(W, ttnn.BufferType.L1),
)
run(
    "rm96x50_w", (1, 1, 96, 64), (1, 1, 96, 50), ttnn.ROW_MAJOR_LAYOUT, L1, L1, ttnn.MemoryConfig(W, ttnn.BufferType.L1)
)
run(
    "rm7x5000_h",
    (1, 1, 7, 5000),
    (1, 1, 7, 5000),
    ttnn.ROW_MAJOR_LAYOUT,
    L1,
    L1,
    ttnn.MemoryConfig(H, ttnn.BufferType.L1),
)
run(
    "rm5000x7_w",
    (1, 1, 5000, 8),
    (1, 1, 5000, 8),
    ttnn.ROW_MAJOR_LAYOUT,
    L1,
    L1,
    ttnn.MemoryConfig(W, ttnn.BufferType.L1),
)
run(
    "tile_4000x8000_w",
    (1, 1, 32, 8000),
    (1, 1, 32, 8000),
    ttnn.TILE_LAYOUT,
    L1,
    L1,
    ttnn.MemoryConfig(W, ttnn.BufferType.L1),
)
run(
    "tile_4000x8000_b",
    (1, 1, 32 * 20, 32 * 20),
    (1, 1, 32 * 20, 32 * 20),
    ttnn.TILE_LAYOUT,
    L1,
    L1,
    ttnn.MemoryConfig(B, ttnn.BufferType.L1),
)
run("rank2_h", (64, 64), (64, 32), ttnn.TILE_LAYOUT, L1, L1, ttnn.MemoryConfig(H, ttnn.BufferType.L1))
run("rank1rm_h", (64,), (32,), ttnn.ROW_MAJOR_LAYOUT, L1, L1, ttnn.MemoryConfig(H, ttnn.BufferType.L1))
run(
    "f32tile_h",
    (1, 1, 128, 128),
    (1, 1, 128, 64),
    ttnn.TILE_LAYOUT,
    L1,
    L1,
    ttnn.MemoryConfig(H, ttnn.BufferType.L1),
    dt=ttnn.float32,
)
run(
    "dram_in_h",
    (1, 1, 128, 128),
    (1, 1, 128, 64),
    ttnn.TILE_LAYOUT,
    ttnn.DRAM_MEMORY_CONFIG,
    ttnn.DRAM_MEMORY_CONFIG,
    ttnn.MemoryConfig(H, ttnn.BufferType.L1),
)
run("none_mc_xH", (1, 1, 128, 128), (1, 1, 128, 64), ttnn.TILE_LAYOUT, sh(H, (32, 128), c4, R), L1, None)
ttnn.close_device(dev)
