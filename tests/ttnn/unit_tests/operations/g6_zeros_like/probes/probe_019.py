import torch, ttnn

dev = ttnn.open_device(device_id=0)
D = ttnn.DRAM_MEMORY_CONFIG
print("SIG copy_host_to_device_tensor", hasattr(ttnn, "copy_host_to_device_tensor"))
TD = {
    ttnn.bfloat16: torch.bfloat16,
    ttnn.float32: torch.float32,
    ttnn.uint16: torch.int32,
    ttnn.uint32: torch.int32,
    ttnn.int32: torch.int32,
    ttnn.uint8: torch.int32,
    ttnn.bfloat8_b: torch.float32,
}
forms = [
    ((32, 32), ttnn.uint32, ttnn.TILE_LAYOUT, dict(dtype=ttnn.bfloat16)),
    ((1, 1, 20, 16), ttnn.bfloat16, ttnn.TILE_LAYOUT, dict(dtype=ttnn.uint16)),
    ((2, 3), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dict(layout=ttnn.TILE_LAYOUT)),
    ((64, 64), ttnn.uint16, ttnn.TILE_LAYOUT, dict(dtype=ttnn.uint32)),
    ((7, 13, 129, 33), ttnn.int32, ttnn.TILE_LAYOUT, dict()),
    ((), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, dict()),
    ((1, 3, 7), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, dict()),
    ((64, 64), ttnn.uint8, ttnn.TILE_LAYOUT, dict()),
]
for shape, dt, lay, kw in forms:
    for opt in (False, True):
        try:
            x = ttnn.from_torch(torch.ones(shape), dtype=dt, layout=lay, device=dev, memory_config=D)
            odt = kw.get("dtype") or dt
            olay = kw.get("layout") or lay
            o = (
                ttnn.from_torch(torch.full(shape, 7.0), dtype=odt, layout=olay, device=dev, memory_config=D)
                if opt
                else None
            )
            nat = ttnn.zeros_like(x, **kw)
            host = ttnn.from_torch(torch.zeros(shape, dtype=TD[odt]), dtype=odt, layout=olay)
            ttnn.synchronize_device(dev)
            dev.clear_program_cache()
            ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
            if opt:
                ttnn.copy_host_to_device_tensor(host, o)
                out = o
            else:
                out = ttnn.to_device(host, dev, memory_config=D)
            g = ttnn.graph.end_graph_capture()
            ttnn.synchronize_device(dev)
            fns = [n["params"].get("name", "") for n in g if n.get("node_type") == "function_start"][:6]
            eq = (
                all(getattr(out, a) == getattr(nat, a) for a in ("shape", "padded_shape", "dtype", "layout"))
                and out.memory_config() == nat.memory_config()
            )
            topo = (
                str(out.tensor_topology()) == str(nat.tensor_topology()) if hasattr(out, "tensor_topology") else "n/a"
            )
            a = ttnn.to_torch(out)
            b = ttnn.to_torch(nat)
            print(
                "FORM",
                shape,
                str(dt)[9:],
                kw,
                opt,
                "| cache",
                dev.num_program_cache_entries(),
                fns,
                "| attrs eq",
                eq,
                "topo",
                topo,
                "| vals eq",
                torch.equal(a, b),
                tuple(out.padded_shape),
            )
        except Exception as e:
            print("FORM", shape, dt, lay, kw, opt, "ERR", str(e).splitlines()[0][:300])
x = ttnn.from_torch(torch.ones(32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
for kw in ("tensor", "input_tensor", "output_tensor"):
    try:
        if kw == "output_tensor":
            ttnn.zeros_like(x, output_tensor=x)
            print("SIG output_tensor ok")
        else:
            ttnn.zeros_like(**{kw: x})
            print("SIG", kw, "ok")
    except Exception as e:
        print("SIG", kw, "ERR", str(e).splitlines()[0][:200])
print("SIG device type", type(dev))
ttnn.close_device(dev)
