import torch, ttnn

device = ttnn.open_device(device_id=0)
try:
    x = torch.rand([12, 100], dtype=torch.bfloat16)
    xt = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    o = ttnn.reshape(xt, [12, 10, 10])
    print("plain", o.memory_config(), o.padded_shape)
    for shp in ([12, 10, 10], [1, 1, 64, 96], [3, 40, 50]):
        for strat in (ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH, ttnn.ShardStrategy.BLOCK):
            try:
                mc = ttnn.create_sharded_memory_config(shp, core_grid=ttnn.CoreGrid(x=1, y=1), strategy=strat)
                print("REQ", shp, strat, mc)
            except Exception as e:
                print("REQ fail", shp, strat, str(e)[:150])
                continue
    sharded = ttnn.create_sharded_memory_config(
        [12, 10, 10], core_grid=ttnn.CoreGrid(x=1, y=1), strategy=ttnn.ShardStrategy.HEIGHT
    )
    g = ttnn.reshape(xt, [12, 10, 10], memory_config=sharded)
    print("GOLD", g.memory_config(), g.padded_shape, g.layout)
    print(torch.equal(ttnn.to_torch(g), x.reshape(12, 10, 10)))
    print("prog entries", device.num_program_cache_entries())
finally:
    ttnn.close_device(device)
