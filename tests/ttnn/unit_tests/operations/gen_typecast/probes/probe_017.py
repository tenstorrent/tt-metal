import torch, ttnn

dev = ttnn.open_device(device_id=0)
try:
    t = torch.randn(1, 1, 128, 128).bfloat16()
    h = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    r = ttnn.typecast(h, dtype=ttnn.float32)
    print("HOST", r.storage_type(), r.dtype, r.layout, r.shape, r.padded_shape)
    hr = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    r = ttnn.typecast(hr, dtype=ttnn.int32)
    print("HOSTRM", r.storage_type(), r.dtype, r.layout, torch.equal(ttnn.to_torch(r), t.float().to(torch.int32)))
    d = ttnn.from_torch(
        torch.randint(-5, 5, (1, 1, 64, 64), dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=dev
    )
    r = ttnn.typecast(d, ttnn.int32)
    print("SAME", r is d, r.buffer_address() == d.buffer_address(), r.memory_config())
    r = ttnn.typecast(d, ttnn.int32, memory_config=ttnn.L1_MEMORY_CONFIG)
    print("SAME-L1", r.buffer_address() == d.buffer_address(), r.memory_config().buffer_type)
    mc = ttnn.create_sharded_memory_config((1, 1, 128, 128), ttnn.CoreGrid(x=4, y=1), ttnn.ShardStrategy.HEIGHT)
    s = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
    r = ttnn.typecast(s, ttnn.float32)
    print("SHARD", r.memory_config())
    r = ttnn.typecast(s, ttnn.float32, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    print("SHARD->DRAM", r.memory_config().memory_layout)
    o = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 128, 128]), ttnn.float32, ttnn.TILE_LAYOUT, dev)
    i = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    r = ttnn.typecast(i, ttnn.float32, output_tensor=o)
    print("OUT", r.buffer_address() == o.buffer_address())
    r = ttnn.typecast(i, ttnn.bfloat16, ttnn.float32)
    print("3ARG", r.dtype)
    try:
        r = ttnn.typecast(i, ttnn.float32, ttnn.float32)
        print("3ARG-mismatch ok", r.dtype)
    except Exception as e:
        print("3ARG-mismatch", str(e)[:200])
    x = ttnn.from_torch(torch.randn(1, 1, 40, 40).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    r = ttnn.typecast(x, ttnn.bfloat8_b)
    print("PAD", r.shape, r.padded_shape)
    xr = ttnn.from_torch(
        torch.randn(1, 1, 40, 40).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev
    )
    try:
        r = ttnn.typecast(xr, ttnn.bfloat8_b)
        print("RM->bf8b", r.layout, r.dtype, r.shape, r.padded_shape)
    except Exception as e:
        print("RM->bf8b err", str(e)[:200])
    f = ttnn.from_torch(torch.randn(1, 1, 32, 32).bfloat16(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    r = ttnn.typecast(f, ttnn.bfloat16)
    print("SAMEBF", r.buffer_address() == f.buffer_address())
finally:
    ttnn.close_device(dev)
