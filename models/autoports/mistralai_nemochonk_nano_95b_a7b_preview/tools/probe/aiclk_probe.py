"""AICLK per chip under load: matmul on all cores (compute-heavy, 32x... large M) and DRAM-streaming loop."""
import time, torch, ttnn
from common import *
mesh = open_mesh((1, 4))
try:
    mp = ttnn.ReplicateTensorToMesh(mesh)
    dev = lambda t, dt=ttnn.bfloat16: ttnn.to_device(ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, mesh_mapper=mp), mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    # compute-heavy: [4096,4096]x[4096,4096] bf16 HiFi2
    a = dev(torch.randn(1, 1, 4096, 4096)); b = dev(torch.randn(1, 1, 4096, 4096))
    # DRAM-heavy: decode-ish [32,3072]x[3072,4608] interleaved bf16 (28MB weight)
    xs = dev(torch.randn(1, 1, 32, 3072)); w = dev(torch.randn(3072, 4608))
    print("RES idle", aiclk(), flush=True)
    for name, fn in [("compute matmul 4096^3", lambda: ttnn.matmul(a, b)), ("dram stream matvec", lambda: ttnn.linear(xs, w))]:
        fn(); ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(20): fn()
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        with Sampler() as s:
            t = time.time(); it = 0
            while time.time() - t < 15:
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False); it += 1
                if it % 10 == 0: ttnn.synchronize_device(mesh)
            ttnn.synchronize_device(mesh)
        print(f"RES aiclk under {name}: samples={len(s.s)} min/chip={[min(x[i] for x in s.s) for i in range(4)]} max/chip={[max(x[i] for x in s.s) for i in range(4)]} median/chip={[sorted(x[i] for x in s.s)[len(s.s)//2] for i in range(4)]} all={[tuple(x) for x in s.s]}", flush=True)
        ttnn.release_trace(mesh, tid)
finally:
    ttnn.close_mesh_device(mesh)
