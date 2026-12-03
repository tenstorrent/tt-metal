import torch, ttnn, math

device = ttnn.open_device(device_id=0)
try:

    def info(name, t):
        mc = t.memory_config()
        print(
            "P:",
            name,
            t.dtype,
            t.layout,
            tuple(t.shape),
            tuple(t.padded_shape),
            "pages",
            t.buffer_num_pages(),
            "apage",
            t.buffer_aligned_page_size(),
            mc.memory_layout,
            mc.buffer_type,
            mc.shard_spec,
            [m for m in dir(t) if "page" in m or "buffer" in m or "shard" in m][:30] if name == "first" else "",
        )

    def mk(shape, dt, lay, mc, tdt=torch.float32):
        return ttnn.from_torch(torch.zeros(shape, dtype=tdt), dtype=dt, layout=lay, device=device, memory_config=mc)

    info("first", mk([64, 64], ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, torch.int16))
    info("u16 512x6", mk([512, 6], ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, torch.int16))
    # block
    for lay in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
        for dt in (ttnn.uint32, ttnn.bfloat16):
            g = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))])
            mc = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.BLOCK_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(g, (64, 32), ttnn.ShardOrientation.ROW_MAJOR),
            )
            info(f"block {lay} {dt}", mk([128, 64], dt, lay, mc))
            g = ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 4), ttnn.CoreCoord(0, 4)),
                ]
            )
            mc = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.WIDTH_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(g, (192, 64), ttnn.ShardOrientation.ROW_MAJOR),
            )
            info(f"width {lay} {dt}", mk([1, 2, 96, 128], dt, lay, mc))
            g = ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1)),
                    ttnn.CoreRange(ttnn.CoreCoord(2, 0), ttnn.CoreCoord(3, 1)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 4), ttnn.CoreCoord(0, 5)),
                ]
            )
            mc = ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(g, (64, 64), ttnn.ShardOrientation.ROW_MAJOR),
            )
            info(f"height {lay} {dt}", mk([512, 64], dt, lay, mc))
    g = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))])
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(g, (64, 25), ttnn.ShardOrientation.ROW_MAJOR),
    )
    t = mk([1, 1, 64, 100], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mc)
    info("w25", t)
    cb = ttnn.cb_descriptor_from_sharded_tensor(0, t)
    print("P: cb", cb.total_size, [(f.page_size) for f in cb.format_descriptors])
    g = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(g, (32, 64), ttnn.ShardOrientation.ROW_MAJOR),
    )
    s = ttnn.typecast(mk([1, 1, 32, 64], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mc), ttnn.fp8_e4m3)
    info("fp8 src", s)
    d = ttnn.typecast(mk([1, 1, 32, 64], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG), ttnn.fp8_e4m3)
    info("fp8 dst", d)
    cb = ttnn.cb_descriptor_from_sharded_tensor(0, s)
    print("P: cb", cb.total_size, [(f.page_size, f.data_format) for f in cb.format_descriptors])
    print("P: ttnn.copy ret", ttnn.copy(s, d) is None)
finally:
    ttnn.close_device(device)
