import torch, ttnn

d = ttnn.open_device(device_id=0)
for ts in [(16, 32), (32, 16), (8, 32)]:
    t = ttnn.from_torch(
        torch.full((1, 1, 96, 128), 5.0, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=d,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        tile=ttnn.Tile(ts),
    )
    o = ttnn.fill(t, 0.0)
    print(
        "R:",
        ts,
        o.tile.tile_shape,
        o.memory_config().buffer_type,
        torch.equal(ttnn.to_torch(o), torch.zeros(1, 1, 96, 128, dtype=torch.bfloat16)),
    )
    o = ttnn.fill(t, 0.0, memory_config=ttnn.L1_MEMORY_CONFIG)
    print("R:", ts, o.tile.tile_shape)
ttnn.close_device(d)
