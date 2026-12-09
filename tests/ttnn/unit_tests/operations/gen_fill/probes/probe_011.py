import torch, ttnn

device = ttnn.open_device(device_id=0)
for mc, name in [(ttnn.DRAM_MEMORY_CONFIG, "dram"), (ttnn.L1_MEMORY_CONFIG, "l1")]:
    for ts in [(16, 32), (32, 16), (8, 32)]:
        for dtype in [ttnn.bfloat16, ttnn.float32]:
            tdt = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
            shape = (1, 1, 64, 256)
            guards = []
            target = None
            for i in range(3):
                g = torch.full(shape, float(i + 2), dtype=tdt)
                guards.append(
                    (g, ttnn.from_torch(g, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc))
                )
                if i == 0:
                    target = ttnn.from_torch(
                        torch.full(shape, -1.0, dtype=tdt),
                        dtype=dtype,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                        memory_config=mc,
                        tile=ttnn.Tile(ts),
                    )
            ok0 = all(torch.equal(ttnn.to_torch(tg), g) for g, tg in guards)
            tv = ttnn.to_torch(target)
            print(
                "RES",
                name,
                ts,
                dtype,
                "guards ok before fill:",
                ok0,
                "target ok:",
                torch.equal(tv, torch.full(shape, -1.0, dtype=tdt)),
                "page",
                target.buffer_page_size(),
                target.buffer_num_pages(),
                [hex(t.buffer_address()) for _, t in guards],
                hex(target.buffer_address()),
            )
ttnn.close_device(device)
