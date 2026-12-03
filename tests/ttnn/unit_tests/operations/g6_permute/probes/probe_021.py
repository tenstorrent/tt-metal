import torch, ttnn, time, cProfile, pstats, io
from ttnn.operations.g6_permute import g6_permute
from ttnn.operations.g6_permute import g6_permute as gp
import importlib

m = importlib.import_module("ttnn.operations.g6_permute.g6_permute")
dev = ttnn.open_device(device_id=0)
x = ttnn.from_torch(torch.rand(1, 6, 16, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
dims = (0, 2, 1, 3)
for _ in range(5):
    ttnn.deallocate(g6_permute(x, dims))
ttnn.synchronize_device(dev)
N = 300
t0 = time.perf_counter()
for _ in range(N):
    ttnn.deallocate(g6_permute(x, dims))
ttnn.synchronize_device(dev)
print("R7HOST g6 per call us", (time.perf_counter() - t0) / N * 1e6)
t0 = time.perf_counter()
for _ in range(N):
    ttnn.deallocate(ttnn.permute(x, dims))
ttnn.synchronize_device(dev)
print("R7HOST stock per call us", (time.perf_counter() - t0) / N * 1e6)
t0 = time.perf_counter()
for _ in range(N):
    m.validate(x, dims)
print("R7HOST validate us", (time.perf_counter() - t0) / N * 1e6)
mem = x.memory_config()
t0 = time.perf_counter()
for _ in range(N):
    m._output_memory_config(x, (0, 2, 1, 3), None)
    m._production_regime(x, (0, 2, 1, 3), mem, 0.0)
print("R7HOST outmem+regime us", (time.perf_counter() - t0) / N * 1e6)
t0 = time.perf_counter()
for _ in range(N):
    m._cache_key(x, (0, 2, 1, 3), m.rows_tile_scatter, mem, 0.0)
print("R7HOST cache_key us", (time.perf_counter() - t0) / N * 1e6)
pr = cProfile.Profile()
pr.enable()
for _ in range(200):
    ttnn.deallocate(g6_permute(x, dims))
pr.disable()
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(12)
print(s.getvalue())
ttnn.close_device(dev)
