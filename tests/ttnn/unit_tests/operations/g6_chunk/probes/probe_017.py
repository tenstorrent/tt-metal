import torch, ttnn

dev = ttnn.open_device(device_id=0)
grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 0))])
for buf in [ttnn.BufferType.L1, ttnn.BufferType.DRAM]:
    for shape, shard in [((2, 1, 1, 70), (1, 1, 1, 32)), ((1, 1, 1, 70), (1, 1, 1, 24))]:
        mem = ttnn.MemoryConfig(buf, ttnn.NdShardSpec(ttnn.Shape(shard), grid))
        t = torch.arange(torch.tensor(shape).prod().item()).reshape(shape).float()
        x = ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mem)
        print(
            "R",
            buf,
            shape,
            shard,
            "pg",
            x.buffer_page_size(),
            "apg",
            x.buffer_aligned_page_size(),
            "np",
            x.buffer_num_pages(),
        )
ttnn.close_device(dev)
