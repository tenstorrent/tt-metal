import torch, ttnn

dev = ttnn.open_device(device_id=0)
for L in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
    for shape in ((64, 64), (4, 64, 64), (2, 3, 64, 64), (2, 2, 3, 32, 64)):
        for d in range(-len(shape), 0):
            for xmc, mc in ((ttnn.L1_MEMORY_CONFIG, None), (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)):
                xt = ttnn.from_torch(torch.randn(shape), dtype=ttnn.bfloat16, layout=L, device=dev, memory_config=xmc)
                it = ttnn.from_torch(
                    torch.zeros(shape, dtype=torch.int32), dtype=ttnn.uint32, layout=L, device=dev, memory_config=xmc
                )
                r = ttnn.gather(xt, d, it, memory_config=mc)
                print(
                    "M",
                    L,
                    len(shape),
                    d,
                    xmc.buffer_type,
                    mc.buffer_type if mc else None,
                    "->",
                    r.memory_config().buffer_type,
                )
ttnn.close_device(dev)
