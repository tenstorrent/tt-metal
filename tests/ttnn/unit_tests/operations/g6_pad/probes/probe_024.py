import sys, threading, time, torch, ttnn
from ttnn.operations.g6_pad import g6_pad as f

g6 = sys.modules[f.__module__]
device = ttnn.open_device(device_id=0)
recs, lock = [], threading.Lock()


def cb(b):
    with lock:
        for r in b.records:
            recs.append((r.end_timestamp - r.start_timestamp) / r.frequency)


print("RESULT active", ttnn.device.IsProgramRealtimeProfilerActive())
h = ttnn.device.RegisterProgramRealtimeProfilerCallback(cb)
torch.manual_seed(0)
x = torch.randn([16, 3, 224, 224])
pad = ((0, 1), (0, 32), (0, 32))


def timed(fn):
    t = ttnn.from_torch(x, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    fn(t, pad, 1)
    ttnn.synchronize_device(device)
    time.sleep(0.05)
    out = []
    for _ in range(3):
        with lock:
            recs.clear()
        fn(t, pad, 1)
        ttnn.synchronize_device(device)
        time.sleep(0.1)
        with lock:
            out.append((round(sum(recs)), len(recs), [round(r) for r in recs]))
    return out


print("RESULT stock", timed(ttnn.pad))
print("RESULT g6 round_trip", timed(g6.g6_pad))
g6.KNOBS["bf8b_round_trip"] = 0
print("RESULT g6 direct", timed(g6.g6_pad))
ttnn.device.UnregisterProgramRealtimeProfilerCallback(h)
ttnn.close_device(device)
