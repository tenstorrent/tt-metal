import torch, ttnn

dev = ttnn.open_device(device_id=0)
D = ttnn.DRAM_MEMORY_CONFIG
forms = [
    # shape, in dtype, in layout, kwargs
    ((32, 32), ttnn.uint32, ttnn.TILE_LAYOUT, dict(dtype=ttnn.bfloat16)),
    ((1, 2, 64, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, dict(dtype=ttnn.float32)),
    ((1, 1, 20, 16), ttnn.bfloat16, ttnn.TILE_LAYOUT, dict(dtype=ttnn.uint16)),
    ((1,), ttnn.float32, ttnn.TILE_LAYOUT, dict(dtype=None, layout=ttnn.TILE_LAYOUT)),
    ((), ttnn.float32, ttnn.TILE_LAYOUT, dict()),
    ((5, 5, 5, 5, 1, 1, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT, dict()),
    ((2, 3), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dict(layout=ttnn.TILE_LAYOUT)),
    ((64, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, dict(layout=ttnn.ROW_MAJOR_LAYOUT)),
    ((64, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, dict(memory_config=ttnn.L1_MEMORY_CONFIG)),
    ((64, 64), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dict(dtype=ttnn.float32)),
    ((64, 64), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dict(dtype=ttnn.uint16)),
    ((0, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, dict()),
    ((), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dict()),
]
for shape, dt, lay, kw in forms:
    try:
        x = ttnn.from_torch(torch.ones(shape), dtype=dt, layout=lay, device=dev, memory_config=D)
        ttnn.synchronize_device(dev)
        n0 = dev.num_program_cache_entries()
        out = ttnn.zeros_like(x, **kw)
        ttnn.synchronize_device(dev)
        n1 = dev.num_program_cache_entries()
        print(
            "FORM",
            shape,
            dt,
            lay,
            kw,
            "| progs",
            n1 - n0,
            "| out",
            tuple(out.shape),
            tuple(out.padded_shape),
            out.dtype,
            out.layout,
            out.memory_config().buffer_type,
            out.buffer_num_pages() if out.logical_volume() else 0,
        )
        # host-write variant
        spec = ttnn.TensorSpec(
            x.shape,
            kw.get("dtype") or x.dtype,
            kw.get("layout") or x.layout,
            kw.get("memory_config") or x.memory_config(),
        )
        print("   spec padded", tuple(spec.padded_shape))
    except Exception as e:
        print("FORM", shape, dt, lay, kw, "ERR", str(e).splitlines()[0][:200])
ttnn.close_device(dev)
