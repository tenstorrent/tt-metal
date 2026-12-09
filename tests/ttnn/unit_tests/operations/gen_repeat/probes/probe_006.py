# A/B device kernel time: stock ttnn.repeat vs gen_repeat via the real-time profiler callback.
import time, torch, ttnn
from ttnn.operations.gen_repeat import gen_repeat

device = ttnn.open_device(device_id=0)
print("PROBE rt active", ttnn.device.IsProgramRealtimeProfilerActive())
recs = []
h = ttnn.device.RegisterProgramRealtimeProfilerCallback(
    lambda b: recs.extend(((r.end_timestamp - r.start_timestamp) / r.frequency, r.core_count) for r in b.records)
)
CASES = [
    ((1, 1, 1, 256), [1, 1, 16, 1], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 1, 1, 9600), [1, 1, 16, 1], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 1, 256, 384), [64, 1, 1, 1], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 1, 256, 512), [1, 16, 1, 1], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 1, 1024, 512), [1, 16, 1, 1], ttnn.bfloat8_b, ttnn.TILE_LAYOUT),
    ((1, 1, 256, 384), [64, 1, 1, 1], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
    ((1, 1, 256, 384), [1, 1, 1, 4], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
    ((1, 1, 256, 30), [1, 1, 1, 8], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 1, 30, 30), [1, 2, 1, 2], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((4, 16, 3, 1), [4, 3, 2, 1], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
    ((2, 3), [4, 3, 2, 1], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
    ((1,), [2048], ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
]


def timed(fn):
    fn()
    ttnn.synchronize_device(device)
    time.sleep(0.05)  # compile + warm
    recs.clear()
    out = fn()
    ttnn.synchronize_device(device)
    time.sleep(0.2)
    return sum(r[0] for r in recs), len(recs), max((r[1] for r in recs), default=0), out


for shape, reps, dt, lay in CASES:
    x = ttnn.from_torch(torch.randn(shape), dtype=dt, layout=lay, device=device)
    s_ns, s_n, s_c, so = timed(lambda: ttnn.repeat(x, reps))
    g_ns, g_n, g_c, go = timed(lambda: gen_repeat(x, reps))
    same = torch.equal(ttnn.to_torch(so), ttnn.to_torch(go))
    print(
        f"PROBE {shape} {reps} {dt} {lay}: stock {s_ns:.0f} ns ({s_n} prog, {s_c} cores) g6 {g_ns:.0f} ns ({g_n} prog, {g_c} cores) ratio {g_ns/max(s_ns,1):.2f} same={same}"
    )
ttnn.device.UnregisterProgramRealtimeProfilerCallback(h)
ttnn.close_device(device)
