import torch, ttnn

dev = ttnn.open_device(device_id=0)
L1 = ttnn.L1_MEMORY_CONFIG
H, W, B = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)
grid = dev.compute_with_storage_grid_size()
print("CASE grid", grid)


def sh(ml, shape, ncores_or_grid, orient=ttnn.ShardOrientation.ROW_MAJOR):
    return ttnn.MemoryConfig(ml, ttnn.BufferType.L1, ttnn.ShardSpec(ncores_or_grid, shape, orient))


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


for ml, n in ((H, "h"), (W, "w"), (B, "b")):
    run(
        "tile128x64_" + n,
        (1, 1, 128, 128),
        (1, 1, 128, 64),
        ttnn.TILE_LAYOUT,
        L1,
        L1,
        ttnn.MemoryConfig(ml, ttnn.BufferType.L1),
    )
    run(
        "rm32x64_" + n,
        (1, 1, 32, 128),
        (1, 1, 32, 64),
        ttnn.ROW_MAJOR_LAYOUT,
        L1,
        L1,
        ttnn.MemoryConfig(ml, ttnn.BufferType.L1),
    )
    run(
        "tile_rank5_" + n,
        (1, 2, 4, 32, 64),
        (1, 2, 4, 32, 32),
        ttnn.TILE_LAYOUT,
        L1,
        L1,
        ttnn.MemoryConfig(ml, ttnn.BufferType.L1),
    )
    run(
        "tile1024x256_" + n,
        (1, 1, 1024, 256),
        (1, 1, 1024, 256),
        ttnn.TILE_LAYOUT,
        L1,
        L1,
        ttnn.MemoryConfig(ml, ttnn.BufferType.L1),
    )
    run(
        "tile4096x64_" + n,
        (1, 1, 4096, 64),
        (1, 1, 4096, 64),
        ttnn.TILE_LAYOUT,
        L1,
        L1,
        ttnn.MemoryConfig(ml, ttnn.BufferType.L1),
    )
    run(
        "rm4096x64_" + n,
        (1, 1, 4096, 64),
        (1, 1, 4096, 64),
        ttnn.ROW_MAJOR_LAYOUT,
        L1,
        L1,
        ttnn.MemoryConfig(ml, ttnn.BufferType.L1),
    )
    run(
        "rm100x50_" + n,
        (1, 1, 100, 64),
        (1, 1, 100, 50),
        ttnn.ROW_MAJOR_LAYOUT,
        L1,
        L1,
        ttnn.MemoryConfig(ml, ttnn.BufferType.L1),
    )
    run(
        "tile100x50_" + n,
        (1, 1, 100, 64),
        (1, 1, 100, 50),
        ttnn.TILE_LAYOUT,
        L1,
        L1,
        ttnn.MemoryConfig(ml, ttnn.BufferType.L1),
    )
    run(
        "tile_dimH_" + n,
        (1, 1, 128, 64),
        (1, 1, 64, 64),
        ttnn.TILE_LAYOUT,
        L1,
        L1,
        ttnn.MemoryConfig(ml, ttnn.BufferType.L1),
        dim=-2,
    )
    run(
        "tile_dram_" + n,
        (1, 1, 128, 128),
        (1, 1, 128, 64),
        ttnn.TILE_LAYOUT,
        L1,
        L1,
        ttnn.MemoryConfig(ml, ttnn.BufferType.DRAM),
    )
# sharded inputs
c4 = ttnn.num_cores_to_corerangeset(4, grid, True)
run(
    "rm_hs_in",
    (1, 1, 64, 64),
    (1, 1, 64, 32),
    ttnn.ROW_MAJOR_LAYOUT,
    sh(H, (16, 64), c4),
    sh(H, (16, 32), c4),
    ttnn.MemoryConfig(H, ttnn.BufferType.L1),
)
for o, on in ((ttnn.ShardOrientation.ROW_MAJOR, "R"), (ttnn.ShardOrientation.COL_MAJOR, "C")):
    c24 = ttnn.num_cores_to_corerangeset(24, grid, True)
    run(
        "rm_ws_idx_" + on,
        (1, 1, 32, 96),
        (1, 1, 32, 96),
        ttnn.ROW_MAJOR_LAYOUT,
        L1,
        sh(W, (32, 4), c24, o),
        ttnn.MemoryConfig(W, ttnn.BufferType.L1),
    )
    run(
        "rm_ws_idx_f32_" + on,
        (1, 1, 32, 96),
        (1, 1, 32, 96),
        ttnn.ROW_MAJOR_LAYOUT,
        L1,
        sh(W, (32, 4), c24, o),
        ttnn.MemoryConfig(W, ttnn.BufferType.L1),
        dt=ttnn.float32,
        idt=ttnn.uint16,
    )
    run(
        "rm_ws_idx_toH_" + on,
        (1, 1, 32, 96),
        (1, 1, 32, 96),
        ttnn.ROW_MAJOR_LAYOUT,
        L1,
        sh(W, (32, 4), c24, o),
        ttnn.MemoryConfig(H, ttnn.BufferType.L1),
    )
    run(
        "rm_hs_in_toW_" + on,
        (1, 1, 64, 64),
        (1, 1, 64, 32),
        ttnn.ROW_MAJOR_LAYOUT,
        sh(H, (16, 64), c4, o),
        sh(H, (16, 32), c4, o),
        ttnn.MemoryConfig(W, ttnn.BufferType.L1),
    )
    run(
        "rm_hs_xonly_" + on,
        (1, 1, 64, 64),
        (1, 1, 64, 32),
        ttnn.ROW_MAJOR_LAYOUT,
        sh(H, (16, 64), c4, o),
        L1,
        ttnn.MemoryConfig(H, ttnn.BufferType.L1),
    )
ttnn.close_device(dev)
