import threading, time, torch, ttnn
from ttnn.operations.g6_pad import g6_pad

dev = ttnn.open_device(device_id=0)
active = ttnn.device.IsProgramRealtimeProfilerActive()
print("active", active)
recs, lock = [], threading.Lock()


def cb(batch):
    with lock:
        for r in batch.records:
            recs.append((r.end_timestamp - r.start_timestamp) / r.frequency)


h = ttnn.device.RegisterProgramRealtimeProfilerCallback(cb) if active else None


def timed(fn, x, *a, **k):
    fn(x, *a, **k)
    ttnn.synchronize_device(dev)
    time.sleep(0.05)
    with lock:
        recs.clear()
    fn(x, *a, **k)
    ttnn.synchronize_device(dev)
    time.sleep(0.1)
    with lock:
        return sum(recs), len(recs)


torch.manual_seed(0)
x = torch.rand(16, 3, 224, 224).bfloat16()
for v in (1, 0):
    a = ttnn.from_torch(x, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    b = ttnn.from_torch(x, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    pad = ((0, 1), (0, 32), (0, 32))
    s = timed(ttnn._ttnn.operations.data_movement.pad_force_native, a, pad, v)
    g = timed(g6_pad, b, pad, v)
    print(f"M bf8b value={v} native: {s[0]:.0f} ns over {s[1]} programs; g6_pad: {g[0]:.0f} ns over {g[1]} programs")
x = torch.rand([1, 1, 45, 70])
a = ttnn.from_torch(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
for ctl in ({"use_multicore": False}, {}):
    s = timed(ttnn._ttnn.operations.data_movement.pad_force_native, a, [[0, 0], [0, 0], [0, 30], [0, 30]], 1.5, **ctl)
    g = timed(g6_pad, a, [[0, 0], [0, 0], [0, 30], [0, 30]], 1.5, **ctl)
    print(f"M fp32 hw_partial {ctl} native: {s[0]:.0f} ns/{s[1]}; g6_pad: {g[0]:.0f} ns/{g[1]}")
# host cost of a program-cache miss for g6 (kernels already on disk)
import time as T

for i in range(3):
    dev.clear_program_cache()
    import ttnn.operations.g6_pad.g6_pad as m

    m._CACHE.clear()
    t0 = T.perf_counter()
    g6_pad(a, [[0, 0], [0, 0], [0, 30], [0, 30]], 1.5)
    ttnn.synchronize_device(dev)
    t1 = T.perf_counter()
    g6_pad(a, [[0, 0], [0, 0], [0, 30], [0, 30]], 1.5)
    ttnn.synchronize_device(dev)
    t2 = T.perf_counter()
    print(f"M host miss {1e6*(t1-t0):.0f} us vs hit {1e6*(t2-t1):.0f} us")
if h:
    ttnn.device.UnregisterProgramRealtimeProfilerCallback(h)
ttnn.close_device(dev)
