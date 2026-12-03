import torch, ttnn
from ttnn.operations.g6_reshape import g6_reshape

dev = ttnn.open_device(device_id=0)
x = ttnn.from_torch(torch.rand(1, 64, 1024, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=dev)
ttnn.ReadDeviceProfiler(dev)
ttnn.get_latest_programs_perf_data()
y = ttnn.reshape(x, [1, 64, 8, 128])
ttnn.synchronize_device(dev)
ttnn.ReadDeviceProfiler(dev)
d = ttnn.get_latest_programs_perf_data()
print("R type", type(d), len(d))
for k, v in d.items():
    print("R key", k, type(v), len(v))
    for p in list(v)[:3]:
        print("R prog", [a for a in dir(p) if not a.startswith("_")])
        print(
            "R",
            p.program_execution_uid,
            {
                kk: (vv.duration if hasattr(vv, "duration") else vv)
                for kk, vv in list(p.program_analyses_results.items())[:6]
            }
            if hasattr(p, "program_analyses_results")
            else p,
        )
ttnn.close_device(dev)
