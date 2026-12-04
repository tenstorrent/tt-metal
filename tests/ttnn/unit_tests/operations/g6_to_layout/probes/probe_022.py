import torch, ttnn

dev = ttnn.open_device(device_id=0)
x = torch.randn(1, 1, 1, 256, dtype=torch.bfloat16)
t = ttnn.from_torch(
    x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
)
ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
b = ttnn.to_layout(t, ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
g = ttnn.graph.end_graph_capture()
for n in g:
    if n.get("node_type") in ("function_start",):
        print("OP", n["params"].get("name"), str(n["params"])[:200])
ttnn.close_device(dev)
