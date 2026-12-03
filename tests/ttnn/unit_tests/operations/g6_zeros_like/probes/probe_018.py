import torch, ttnn

dev = ttnn.open_device(device_id=0)
D = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG
forms = [
    ((32, 32), ttnn.uint32, ttnn.TILE_LAYOUT, dict(dtype=ttnn.bfloat16)),
    ((32, 32), ttnn.uint32, ttnn.TILE_LAYOUT, dict(dtype=ttnn.uint32)),
    ((32, 32), ttnn.uint32, ttnn.TILE_LAYOUT, dict()),
    ((1, 2, 64, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, dict(dtype=ttnn.float32)),
    ((1, 1, 20, 16), ttnn.bfloat16, ttnn.TILE_LAYOUT, dict(dtype=ttnn.uint16)),
    ((1, 1, 20, 16), ttnn.bfloat16, ttnn.TILE_LAYOUT, dict()),
    ((1,), ttnn.float32, ttnn.TILE_LAYOUT, dict(dtype=None, layout=ttnn.TILE_LAYOUT)),
    ((), ttnn.float32, ttnn.TILE_LAYOUT, dict()),
    ((), ttnn.bfloat16, ttnn.TILE_LAYOUT, dict()),
    ((5, 5, 5, 5, 1, 1, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT, dict()),
    ((2, 3), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dict(layout=ttnn.TILE_LAYOUT)),
    ((64, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, dict(layout=ttnn.ROW_MAJOR_LAYOUT)),
    ((64, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, dict(memory_config=L1)),
    ((64, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, dict(dtype=ttnn.bfloat16)),
    ((64, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, dict(dtype=ttnn.bfloat8_b)),
    ((64, 64), ttnn.uint16, ttnn.TILE_LAYOUT, dict(dtype=ttnn.uint32)),
    ((64, 64), ttnn.uint16, ttnn.TILE_LAYOUT, dict()),
    ((64, 64), ttnn.int32, ttnn.TILE_LAYOUT, dict()),
    ((64, 64), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dict(dtype=ttnn.float32)),
    ((0, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, dict()),
    ((), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dict()),
]
for shape, dt, lay, kw in forms:
    for opt in (False, True):
        try:
            x = ttnn.from_torch(torch.ones(shape), dtype=dt, layout=lay, device=dev, memory_config=D)
            o = None
            if opt:
                o = ttnn.from_torch(
                    torch.full(shape, 7.0),
                    dtype=kw.get("dtype") or dt,
                    layout=kw.get("layout") or lay,
                    device=dev,
                    memory_config=kw.get("memory_config") or D,
                )
            ttnn.synchronize_device(dev)
            dev.clear_program_cache()
            ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
            out = ttnn.zeros_like(x, optional_tensor=o, **kw) if opt else ttnn.zeros_like(x, **kw)
            g = ttnn.graph.end_graph_capture()
            ttnn.synchronize_device(dev)
            n1 = dev.num_program_cache_entries()
            progs = [n["params"].get("name", "") for n in g if n.get("node_type") in ("device_operation", "program")]
            fns = [n["params"].get("name", "") for n in g if n.get("node_type") == "function_start"][:6]
            same = opt and out.buffer_address() == o.buffer_address()
            vals = ttnn.to_torch(out).float().abs().sum().item() if out.logical_volume() else 0
            print(
                "FORM",
                shape,
                str(dt)[9:],
                str(lay)[7:],
                {k: str(v) for k, v in kw.items()},
                "opt" if opt else "new",
                "| cache",
                n1,
                progs[:2],
                fns,
                "| same",
                same,
                "| out",
                tuple(out.shape),
                tuple(out.padded_shape),
                str(out.dtype)[9:],
                str(out.layout)[7:],
                str(out.memory_config().buffer_type)[11:],
                "sum",
                vals,
            )
        except Exception as e:
            print("FORM", shape, dt, lay, kw, opt, "ERR", str(e).splitlines()[0][:200])
ttnn.close_device(dev)
