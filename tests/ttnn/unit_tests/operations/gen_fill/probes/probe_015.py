import torch, ttnn

dev = ttnn.open_device(device_id=0)


def alloc(shape, mc, tile_shape, tv):
    guards, target = [], None
    for i in range(3):
        g = torch.full(shape, float(i + 2), dtype=torch.bfloat16)
        guards.append(
            (g, ttnn.from_torch(g, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc))
        )
        if i == 0:
            target = ttnn.from_torch(
                torch.full(shape, tv, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=mc,
                tile=ttnn.Tile(tile_shape),
            )
    return target, guards


def report(tag, target, guards, tv):
    t = ttnn.to_torch(target)
    print(
        tag,
        "target uniq",
        torch.unique(t.float()).tolist()[:6],
        "addr",
        target.buffer_address(),
        "pages",
        target.buffer_num_pages(),
        target.buffer_page_size(),
    )
    for i, (g, tg) in enumerate(guards):
        r = ttnn.to_torch(tg)
        bad = r != g
        print(
            "  guard",
            i,
            "addr",
            tg.buffer_address(),
            "ok"
            if not bad.any()
            else f"BAD n={int(bad.sum())} vals={torch.unique(r[bad].float()).tolist()[:5]} rows={torch.nonzero(bad)[:,2].unique().tolist()[:8]}",
        )


for mc, mcn in [(ttnn.L1_MEMORY_CONFIG, "l1"), (ttnn.DRAM_MEMORY_CONFIG, "dram")]:
    for ts in [(16, 32), (32, 16), (8, 32)]:
        target, guards = alloc((1, 1, 96, 128), mc, ts, 5.0)
        report(f"{mcn} {ts} after upload", target, guards, 5.0)
        ttnn.zeros_like(target, optional_tensor=target)
        report(f"{mcn} {ts} after zeros_like", target, guards, 5.0)
        del target, guards
ttnn.close_device(dev)
