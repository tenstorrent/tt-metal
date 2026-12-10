# A/B device kernel time (median of 11 launches): stock ttnn.repeat vs gen_repeat on the sharded call forms.
import sys, time, statistics, torch, ttnn

sys.path.insert(0, "tests/ttnn/unit_tests/operations/gen_repeat")
from test_gen_repeat_sharded import CASES
from ttnn.operations.gen_repeat import gen_repeat

device = ttnn.open_device(device_id=0)
recs = []
h = ttnn.device.RegisterProgramRealtimeProfilerCallback(
    lambda b: recs.extend(((r.end_timestamp - r.start_timestamp) / r.frequency, r.core_count) for r in b.records)
)


def timed(fn, n=11):
    fn()
    ttnn.synchronize_device(device)
    time.sleep(0.05)
    per = []
    for _ in range(n):
        recs.clear()
        fn()
        ttnn.synchronize_device(device)
        time.sleep(0.03)
        per.append((sum(r[0] for r in recs), len(recs)))
    return statistics.median(p[0] for p in per), max(p[1] for p in per)


extra = [
    ("big_h_W2", (1, 1, 1024, 256), (1, 1, 1, 2), ttnn.TILE_LAYOUT, None, None),
    ("big_h_N4", (1, 1, 1024, 256), (4, 1, 1, 1), ttnn.TILE_LAYOUT, None, None),
]
for name, shape, reps, layout, in_mc, out_mc in list(CASES):
    for dt in (ttnn.bfloat16,):
        try:
            x = ttnn.from_torch(torch.rand(shape), dtype=dt, layout=layout, device=device, memory_config=in_mc(device))
            kw = {} if out_mc is None else {"memory_config": out_mc(device)}
            s_ns, s_n = timed(lambda: ttnn.repeat(x, list(reps), **kw))
            g_ns, g_n = timed(lambda: gen_repeat(x, list(reps), **kw))
            print(
                f"PROBE {name:28s} stock {s_ns:9.0f} ns ({s_n} prog)  g6 {g_ns:9.0f} ns ({g_n} prog)  ratio {g_ns / max(s_ns, 1):.2f}"
            )
        except Exception as e:
            print("PROBE", name, "ERR", str(e)[:150])
ttnn.device.UnregisterProgramRealtimeProfilerCallback(h)
ttnn.close_device(device)
