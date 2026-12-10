import torch, ttnn

dev = ttnn.open_device(device_id=0)
D = [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.uint32, ttnn.int32, ttnn.float32, ttnn.uint16, ttnn.uint8]
TD = {
    ttnn.bfloat16: torch.bfloat16,
    ttnn.float32: torch.float32,
    ttnn.bfloat8_b: torch.float32,
    ttnn.bfloat4_b: torch.float32,
    ttnn.uint32: torch.int32,
    ttnn.int32: torch.int32,
    ttnn.uint16: torch.int16,
    ttnn.uint8: torch.uint8,
}
for s in D:
    x = torch.tensor([[0, 1, 2, 3, 5, 7, 100, 255, 256, 257, 1000, -1, -5, 30000, 65537, 300001] * 4] * 32)
    if s == ttnn.uint8:
        x = x.clamp(0, 255)
    if s == ttnn.uint16:
        x = x.clamp(0, 65535)
    if s == ttnn.uint32:
        x = x.clamp(0)
    if s in (ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b):
        x = x.float() + 0.4
    xt = x.to(TD[s]) if s != ttnn.uint16 else x.to(torch.int32)
    try:
        t = ttnn.from_torch(xt, dtype=s, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    except Exception as e:
        print("P mk", s, e)
        continue
    print("P SRC", s, ttnn.to_torch(t)[0, :16].tolist())
    for d in D:
        if d == s:
            continue
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
        o = ttnn.to_memory_config(t, ttnn.L1_MEMORY_CONFIG, dtype=d)
        g = ttnn.graph.end_graph_capture()
        names = sorted({n.get("params", {}).get("name", "") for n in g if n.get("node_type") == "function_start"})
        ot = ttnn.to_torch(o)
        print(
            f"P {s}->{d} {[n for n in names if 'Device' in n or 'typecast' in n.lower() or 'copy' in n.lower()]} {ot[0,:16].tolist()}"
        )
ttnn.close_device(dev)
