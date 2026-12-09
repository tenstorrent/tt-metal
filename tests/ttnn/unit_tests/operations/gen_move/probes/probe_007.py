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


cases = [
    ((2, 3, 40, 64), ttnn.TILE_LAYOUT, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG),
    ((2, 3, 40, 64), ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG),
    ((1, 1, 8000, 64), ttnn.TILE_LAYOUT, ttnn.bfloat8_b, ttnn.L1_MEMORY_CONFIG),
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
]
for shp, lay, dt, mc in cases:
    try:
        a = ttnn.from_torch(torch.randn(shp), dtype=dt, layout=lay, device=dev, memory_config=mc)
        s = a.spec
        r = ttnn.experimental_get_l1_occupied_ranges(dev, ttnn.MeshCoordinate(0, 0), ttnn.CoreCoord(0, 0))
        nb = 110
        for f in [
            lambda: s.compute_consumed_memory_bytes_per_bank(16, nb),
            lambda: s.compute_consumed_memory_bytes_per_bank(page_alignment=16, num_banks=nb),
        ]:
            try:
                B = f()
                break
            except Exception as e:
                B = str(e)[:100]
        print(
            "R",
            shp,
            lay,
            dt,
            str(mc.memory_layout),
            "B=",
            B,
            "occupied",
            r,
            "addr",
            a.buffer_address(),
            "pages",
            a.buffer_num_pages(),
            a.buffer_aligned_page_size(),
        )
        ttnn.deallocate(a)
    except Exception as e:
        print("ERR", shp, type(e).__name__, str(e)[:300])
ttnn.close_device(dev)
