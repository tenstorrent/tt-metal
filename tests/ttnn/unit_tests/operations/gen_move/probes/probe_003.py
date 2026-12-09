import torch, ttnn

dev = ttnn.open_device(device_id=0)


def count_ops(fn):
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    out = fn()
    g = ttnn.graph.end_graph_capture()
    names = [n.get("params", {}).get("name", "") for n in g if n.get("node_type") == "function_start"]
    progs = [n for n in g if n.get("node_type") in ("device_operation",)]
    return out, names, [p.get("params", {}).get("name") for p in progs]


x = ttnn.from_torch(torch.randn(1, 1, 64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
y, names, progs = count_ops(lambda: ttnn.move(x))
print("G same:", names, progs)
cases = []
dts = [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.uint32, ttnn.int32, ttnn.uint16, ttnn.uint8]
for dt in dts:
    for lay in [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
        for mc in [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG]:
            try:
                tt = torch.randint(0, 100, (2, 3, 40, 64)).to(
                    torch.float32
                    if dt in (ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b)
                    else torch.int32
                )
                if dt == ttnn.uint8 or dt == ttnn.uint16:
                    tt = tt.to(torch.int32)
                a = ttnn.from_torch(tt, dtype=dt, layout=lay, device=dev, memory_config=mc)
                hole = ttnn.from_torch(
                    torch.zeros(1, 1, 32, 32),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=dev,
                    memory_config=mc,
                )
                b = ttnn.from_torch(tt, dtype=dt, layout=lay, device=dev, memory_config=mc)
                ttnn.deallocate(hole)
                ab = b.buffer_address()
                o = ttnn.move(b)
                print(
                    "R",
                    dt,
                    lay,
                    mc.buffer_type,
                    "d=",
                    o.buffer_address() - ab,
                    o.shape,
                    o.padded_shape,
                    o.dtype,
                    o.layout,
                    b.is_allocated(),
                )
            except Exception as e:
                print(
                    "ERR",
                    dt,
                    lay,
                    mc.buffer_type,
                    type(e).__name__,
                    str(e).split("\n")[0][:200],
                    str(e).split("info:")[-1][:150].replace("\n", " "),
                )
ttnn.close_device(dev)
