import torch, ttnn

device = ttnn.open_device(device_id=0)
t = ttnn.from_torch(
    torch.zeros((1, 1, 32, 32), dtype=torch.int8), dtype=ttnn.int8, layout=ttnn.TILE_LAYOUT, device=device
)
try:
    ttnn.fill(t, 7)
except Exception as e:
    print("RES", type(e).__mro__, repr(str(e))[:600])
for ts in [(32, 32), (16, 32)]:
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))})
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [16, 256], ttnn.ShardOrientation.ROW_MAJOR),
    )
    x = (
        ttnn.from_torch(
            torch.ones((1, 1, 64, 256)),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=mc,
            tile=ttnn.Tile(ts) if ts != (32, 32) else None,
        )
        if ts != (32, 32)
        else None
    )
    if x is None:
        continue
    cb = ttnn.cb_descriptor_from_sharded_tensor(0, x)
    print(
        "RES",
        ts,
        cb.total_size,
        cb.core_ranges,
        [(f.buffer_index, f.page_size) for f in cb.format_descriptors],
        x.buffer_num_pages(),
        x.buffer_aligned_page_size(),
        x.memory_config(),
    )
    print("RES dir", [a for a in dir(x) if "buffer" in a or "shard" in a])
ttnn.close_device(device)
