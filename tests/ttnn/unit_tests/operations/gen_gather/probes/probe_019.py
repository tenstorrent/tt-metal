import torch, ttnn
from ttnn.operations.gen_gather.gen_gather import gen_gather

dev = ttnn.open_device(device_id=0)
x = ttnn.from_torch(torch.rand(64, 128, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=dev)
i = ttnn.from_torch(
    torch.randint(0, 64, (32, 128), dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=dev
)
ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
o = gen_gather(x, 0, i)
ttnn.synchronize_device(dev)
g = ttnn.graph.end_graph_capture()
for n in g:
    if n.get("node_type") == "function_start" and "program_factory_type" in n.get("params", {}):
        print("NODE", n["params"].get("program_factory_type"), n["params"].get("program_cache_hit"))
ttnn.close_device(dev)
