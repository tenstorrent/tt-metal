import torch, ttnn

dev = ttnn.open_device(device_id=0)
for it in range(3):
    for dt_in, dt_out, opt in [
        (ttnn.bfloat16, ttnn.bfloat4_b, False),
        (ttnn.bfloat16, ttnn.bfloat4_b, True),
        (ttnn.bfloat4_b, None, False),
        (ttnn.bfloat16, ttnn.bfloat8_b, False),
        (ttnn.bfloat8_b, ttnn.bfloat4_b, False),
    ]:
        x = ttnn.from_torch(torch.randn(64, 64), dtype=dt_in, layout=ttnn.TILE_LAYOUT, device=dev)
        o = (
            ttnn.from_torch(torch.full((64, 64), 7.0), dtype=dt_out or dt_in, layout=ttnn.TILE_LAYOUT, device=dev)
            if opt
            else None
        )
        ttnn.synchronize_device(dev)
        dev.clear_program_cache()
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
        kw = {} if dt_out is None else {"dtype": dt_out}
        out = ttnn.zeros_like(x, optional_tensor=o, **kw) if opt else ttnn.zeros_like(x, **kw)
        g = ttnn.graph.end_graph_capture()
        ttnn.synchronize_device(dev)
        fns = [n["params"].get("name", "") for n in g if n.get("node_type") == "function_start"][:6]
        print("FORM", it, dt_in, dt_out, opt, dev.num_program_cache_entries(), fns, str(out.tensor_topology())[:60])
ttnn.close_device(dev)
