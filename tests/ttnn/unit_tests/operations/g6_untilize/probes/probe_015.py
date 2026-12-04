import torch, ttnn
from ttnn.operations.g6_untilize import g6_untilize

dev = ttnn.open_device(device_id=0)
x = torch.randint(0, 2**31 - 1, (1, 1, 32, 128), dtype=torch.int32)
t = ttnn.from_torch(x, dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=dev)
g6_untilize(t)
ttnn.synchronize_device(dev)
ttnn.ReadDeviceProfiler(dev)
ttnn.get_latest_programs_perf_data()
g6_untilize(t)
ttnn.synchronize_device(dev)
ttnn.ReadDeviceProfiler(dev)
d = ttnn.get_latest_programs_perf_data()
print("D", type(d), d if not hasattr(d, "items") else list(d.items())[:1])
try:
    for k, v in d.items():
        for p in v:
            print("D", [a for a in dir(p) if not a.startswith("_")])
            print(
                "D",
                p.program_execution_uid if hasattr(p, "program_execution_uid") else "",
                getattr(p, "program_analyses_results", None),
            )
            break
except Exception as e:
    print("ERR", e)
ttnn.close_device(dev)
