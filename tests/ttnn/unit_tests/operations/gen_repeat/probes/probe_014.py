SEL = {
    "ones_height_to_width",
    "col_height_to_height",
    "hotspot_height_x8",
    "hotspot_height_dram",
    "height_default",
    "rm_height_to_height_nospec",
    "rm_height_last_dim",
    "i2s_rm_H",
}
# A/B device kernel time (median of 11): stock vs gen_repeat with SHARD_STATIONARY on / off, height-sharded inputs.
import sys, time, statistics, torch, ttnn

sys.path.insert(0, "tests/ttnn/unit_tests/operations/gen_repeat")
import test_gen_repeat_sharded as T
from ttnn.operations.gen_repeat import gen_repeat
import ttnn.operations.gen_repeat.gen_repeat_program_descriptor as PD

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
        per.append(sum(r[0] for r in recs))
    return statistics.median(per)


TL, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
cases = [c for c in T.CASES if c[0] in SEL] + [
    (
        "big_h8_W2",
        (1, 1, 1024, 256),
        (1, 1, 1, 2),
        TL,
        T.height((1, 1, 1024, 256), n=8),
        T.fixed(ttnn.L1_MEMORY_CONFIG),
    ),
    (
        "big_h8_N4",
        (1, 1, 1024, 256),
        (4, 1, 1, 1),
        TL,
        T.height((1, 1, 1024, 256), n=8),
        T.fixed(ttnn.DRAM_MEMORY_CONFIG),
    ),
    (
        "big_h64_N4",
        (1, 1, 2048, 256),
        (4, 1, 1, 1),
        TL,
        T.height((1, 1, 2048, 256), n=64),
        T.fixed(ttnn.DRAM_MEMORY_CONFIG),
    ),
    ("big_h8_W2_def", (1, 1, 1024, 256), (1, 1, 1, 2), TL, T.height((1, 1, 1024, 256), n=8), None),
    ("rm_h8_W3", (1, 1, 1024, 256), (1, 1, 1, 3), RM, T.height((1, 1, 1024, 256), RM, n=8), None),
    ("rm_il_W4_dram", (1, 1, 256, 384), (1, 1, 1, 4), RM, T.fixed(ttnn.DRAM_MEMORY_CONFIG), None),
    ("rm_il_W2_l1", (1, 1, 1024, 256), (1, 1, 1, 2), RM, T.fixed(ttnn.L1_MEMORY_CONFIG), None),
    ("rm_il_W8_small", (1, 1, 64, 64), (1, 1, 1, 8), RM, T.fixed(ttnn.DRAM_MEMORY_CONFIG), None),
    ("rm_h4_W2_small", (1, 1, 128, 64), (1, 1, 1, 2), RM, T.height((1, 1, 128, 64), RM), None),
    (
        "rm_h16_N2",
        (1, 4, 256, 256),
        (2, 1, 1, 1),
        RM,
        T.height((1, 4, 256, 256), RM, n=16),
        T.fixed(ttnn.L1_MEMORY_CONFIG),
    ),
]
for name, shape, reps, layout, in_mc, out_mc in cases:
    x = ttnn.from_torch(
        torch.rand(shape), dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=in_mc(device)
    )
    kw = {} if out_mc is None else {"memory_config": out_mc(device)}
    s_ns = timed(lambda: ttnn.repeat(x, list(reps), **kw))
    res = []
    for st, ww in ((False, False), (True, False), (False, True), (True, True)):
        PD.SHARD_STATIONARY, PD.WIDEN_ON_WRITE = st, ww
        res.append(timed(lambda: gen_repeat(x, list(reps), **kw)))
        o = gen_repeat(x, list(reps), **kw)
        assert torch.equal(ttnn.to_torch(o.cpu().to(RM)), ttnn.to_torch(ttnn.repeat(x, list(reps), **kw).cpu().to(RM)))
    print(
        f"PROBE {name:26s} stock {s_ns:8.0f} | sp {res[0]/s_ns:.2f} st {res[1]/s_ns:.2f} sp+ww {res[2]/s_ns:.2f} st+ww {res[3]/s_ns:.2f}"
    )
ttnn.device.UnregisterProgramRealtimeProfilerCallback(h)
ttnn.close_device(device)
