import torch, ttnn, time
from ttnn.operations.g6_zeros_like import g6_zeros_like

dev = ttnn.open_device(device_id=0, trace_region_size=1 << 20)
x = ttnn.from_torch(
    torch.randn(1, 3, 2560),
    dtype=ttnn.bfloat16,
    layout=ttnn.ROW_MAJOR_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
nat = ttnn.zeros_like(x)
print("RES native same buffer as input:", nat.buffer_address() == x.buffer_address())
for name, fn in (("ours", g6_zeros_like), ("stock", ttnn.zeros_like)):
    for _ in range(20):
        ttnn.deallocate(fn(x))
    ttnn.synchronize_device(dev)
    t = time.perf_counter()
    for _ in range(500):
        o = fn(x)
        ttnn.deallocate(o)
    ttnn.synchronize_device(dev)
    print("RES", name, "host wall us/call", (time.perf_counter() - t) / 500 * 1e6)
for name, fn in (("ours", g6_zeros_like), ("stock", ttnn.zeros_like)):
    try:
        tid = ttnn.begin_trace_capture(dev, cq_id=0)
        o = fn(x)
        ttnn.end_trace_capture(dev, tid, cq_id=0)
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        print("RES", name, "trace ok, zeros:", int((ttnn.to_torch(o) != 0).sum()) == 0)
        ttnn.release_trace(dev, tid)
    except Exception as e:
        print("ERR", name, "trace failed:", str(e).splitlines()[0][:200])
        try:
            ttnn.end_trace_capture(dev, tid, cq_id=0)
        except Exception:
            pass
ttnn.close_device(dev)
