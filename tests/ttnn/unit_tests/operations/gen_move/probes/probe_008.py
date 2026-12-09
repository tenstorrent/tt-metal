import torch, ttnn

dev = ttnn.open_device(device_id=0)


def sh(layout, shape_hw, grid, bt=ttnn.BufferType.L1):
    return ttnn.MemoryConfig(
        layout,
        bt,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid))}),
            list(shape_hw),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )


D = ttnn.DRAM_MEMORY_CONFIG
cases = [
    ((2, 3, 40, 64), ttnn.TILE_LAYOUT, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG),
    ((2, 3, 40, 64), ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG),
    ((1, 1, 8000, 64), ttnn.TILE_LAYOUT, ttnn.bfloat8_b, ttnn.L1_MEMORY_CONFIG),
    ((3, 5), ttnn.ROW_MAJOR_LAYOUT, ttnn.uint8, ttnn.L1_MEMORY_CONFIG),
    ((1, 1, 256, 256), ttnn.TILE_LAYOUT, ttnn.bfloat16, sh(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (32, 256), (7, 0))),
    ((1, 1, 250, 256), ttnn.TILE_LAYOUT, ttnn.bfloat16, sh(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (64, 256), (1, 1))),
    (
        (1, 1, 250, 250),
        ttnn.ROW_MAJOR_LAYOUT,
        ttnn.bfloat16,
        sh(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (64, 250), (1, 1)),
    ),
    (
        (1, 1, 256, 256),
        ttnn.ROW_MAJOR_LAYOUT,
        ttnn.float32,
        sh(ttnn.TensorMemoryLayout.BLOCK_SHARDED, (64, 64), (3, 3)),
    ),
    ((1, 1, 2048, 256), ttnn.TILE_LAYOUT, ttnn.bfloat8_b, sh(ttnn.TensorMemoryLayout.BLOCK_SHARDED, (256, 32), (7, 7))),
    ((1, 12, 40, 256), ttnn.TILE_LAYOUT, ttnn.bfloat16, D),
    ((1, 12, 40, 250), ttnn.ROW_MAJOR_LAYOUT, ttnn.float32, D),
    (
        (1, 1, 256, 256),
        ttnn.TILE_LAYOUT,
        ttnn.bfloat16,
        sh(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (64, 256), (2, 0), ttnn.BufferType.DRAM),
    ),
]
for shp, lay, dt, mc in cases:
    try:
        a = ttnn.from_torch(torch.randn(shp), dtype=dt, layout=lay, device=dev, memory_config=mc)
        b = ttnn.from_torch(torch.randn(shp), dtype=dt, layout=lay, device=dev, memory_config=mc)
        s = a.spec
        nb = 110 if mc.buffer_type == ttnn.BufferType.L1 else 8
        al = 16 if mc.buffer_type == ttnn.BufferType.L1 else 64
        B = s.compute_consumed_memory_bytes_per_bank(al, nb)
        print(
            "R",
            shp,
            lay,
            dt,
            str(mc.memory_layout),
            mc.buffer_type,
            "B=",
            B,
            "gap",
            abs(a.buffer_address() - b.buffer_address()),
            "pages",
            a.buffer_num_pages(),
            a.buffer_aligned_page_size(),
        )
        ttnn.deallocate(a)
        ttnn.deallocate(b)
    except Exception as e:
        print("ERR", shp, type(e).__name__, str(e)[:300])
ttnn.close_device(dev)
