import torch, ttnn, statistics, threading, time
from ttnn.operations.g6_tilize_with_zero_padding import g6_tilize_with_zero_padding

dev = ttnn.open_device(device_id=0)
print("active", ttnn.device.IsProgramRealtimeProfilerActive())
recs = []


def cb(batch):
    for r in batch.records:
        recs.append((int(r.runtime_id), (r.end_timestamp - r.start_timestamp) / r.frequency, int(r.core_count)))


h = ttnn.device.RegisterProgramRealtimeProfilerCallback(cb)


def measure(fn, x, n=30):
    for _ in range(3):
        fn(x)
    ttnn.synchronize_device(dev)
    time.sleep(0.2)
    recs.clear()
    s = int(ttnn._ttnn.get_device_operation_id())
    for _ in range(n):
        fn(x)
    e = int(ttnn._ttnn.get_device_operation_id())
    ttnn.synchronize_device(dev)
    time.sleep(0.5)
    ids = {(s + i) & 0xFFFF for i in range(e - s)}
    v = [r for r in recs if r[0] in ids]
    return statistics.median([r[1] for r in v]), min(r[1] for r in v), v[0][2], len(v)


for shape in [(1, 1, 1000, 512), (1, 1, 100, 256), (1, 1, 33, 64)]:
    t = torch.randn(shape).bfloat16()
    x = ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    a = measure(g6_tilize_with_zero_padding, x)
    b = measure(lambda y: ttnn.tilize_with_zero_padding(y, memory_config=ttnn.DRAM_MEMORY_CONFIG), x)
    print(
        "RES",
        shape,
        "op median/min/cores/n",
        [round(q) if isinstance(q, float) else q for q in a],
        "stock",
        [round(q) if isinstance(q, float) else q for q in b],
    )
ttnn.device.UnregisterProgramRealtimeProfilerCallback(h)
ttnn.close_device(dev)
