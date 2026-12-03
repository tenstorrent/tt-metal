import torch, ttnn
from ttnn._ttnn.operations.creation import zeros_like as nzl

dev = ttnn.open_device(device_id=0)
dev.enable_program_cache()
forms = [
    ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    ((1, 12, 128, 128), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
    ((3000,), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 3, 7), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
    ((12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    ((5, 1, 32, 256), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
    ((1, 3, 2560), ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG),
]
for shape, dt, lay, mc in forms:
    for opt in (False, True):
        x = ttnn.from_torch(torch.randn(shape), dtype=dt, layout=lay, device=dev, memory_config=mc)
        o = ttnn.from_torch(torch.full(shape, 7.0), dtype=dt, layout=lay, device=dev, memory_config=mc) if opt else None
        ttnn.synchronize_device(dev)
        n0 = dev.num_program_cache_entries()
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
        out = nzl(x, optional_tensor=o) if opt else nzl(x)
        g = ttnn.graph.end_graph_capture()
        ttnn.synchronize_device(dev)
        n1 = dev.num_program_cache_entries()
        names = [n["params"].get("name", "") for n in g if n.get("node_type") == "function_start"]
        progs = [n for n in g if n.get("node_type") in ("device_operation", "program")]
        same = opt and out.buffer_address() == o.buffer_address()
        print(
            shape,
            dt,
            lay,
            mc.buffer_type,
            "opt" if opt else "new",
            "cache+",
            n1 - n0,
            "devops",
            [p["params"].get("name", "") for p in progs][:3],
            "funcs",
            names[:6],
            "same_buf",
            same,
            "nz",
            int((ttnn.to_torch(out).float() != 0).sum()),
        )
ttnn.close_device(dev)
