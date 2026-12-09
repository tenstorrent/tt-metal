SEL = {
    "ones_height_to_width",
    "ones_nd_to_nd",
    "tile_subtile_height",
    "i2s_shrink_B",
    "block_irregular_h",
    "i2s_rm_H",
    "block_default",
    "height_default",
    "rm_height_to_height_nospec",
    "width_to_height",
    "i2nd_round_robin",
    "rm_i2nd",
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
cases = [c for c in T.CASES if SEL is None or c[0] in SEL] + [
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
        "big_h8_HW_out_h",
        (1, 1, 1024, 256),
        (1, 1, 2, 2),
        TL,
        T.fixed(ttnn.L1_MEMORY_CONFIG),
        T.specless(ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
    ),
    (
        "big_i2b",
        (1, 1, 1024, 512),
        (1, 1, 1, 2),
        TL,
        T.fixed(ttnn.DRAM_MEMORY_CONFIG),
        T.specless(ttnn.TensorMemoryLayout.BLOCK_SHARDED),
    ),
    (
        "big_i2w",
        (1, 1, 256, 1024),
        (1, 1, 1, 2),
        TL,
        T.fixed(ttnn.DRAM_MEMORY_CONFIG),
        T.specless(ttnn.TensorMemoryLayout.WIDTH_SHARDED),
    ),
    (
        "rm_i2h_N4",
        (1, 1, 1024, 256),
        (4, 1, 1, 1),
        RM,
        T.fixed(ttnn.DRAM_MEMORY_CONFIG),
        T.specless(ttnn.TensorMemoryLayout.HEIGHT_SHARDED),
    ),
    ("p1_il", (1, 1, 1, 256), (1, 1, 16, 1), TL, T.fixed(ttnn.DRAM_MEMORY_CONFIG), None),
    ("il_9600", (1, 1, 1, 9600), (1, 1, 16, 1), TL, T.fixed(ttnn.DRAM_MEMORY_CONFIG), None),
    ("il_N64", (1, 1, 256, 384), (64, 1, 1, 1), TL, T.fixed(ttnn.DRAM_MEMORY_CONFIG), None),
    ("il_mla", (1, 1, 256, 512), (1, 16, 1, 1), TL, T.fixed(ttnn.DRAM_MEMORY_CONFIG), None),
    ("il_rm_N64", (1, 1, 256, 384), (64, 1, 1, 1), RM, T.fixed(ttnn.DRAM_MEMORY_CONFIG), None),
    ("il_gather", (1, 1, 256, 30), (1, 1, 1, 8), TL, T.fixed(ttnn.DRAM_MEMORY_CONFIG), None),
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
    s_ns = max(timed(lambda: ttnn.repeat(x, list(reps), **kw)), 1)
    res = []
    for bal, risc in ((2, 1), (2, 2), (1000, 1), (1000, 2)):
        PD.GATHER_BALANCE, PD.GATHER_RISCS = bal, risc
        res.append(timed(lambda: gen_repeat(x, list(reps), **kw)))
    o = gen_repeat(x, list(reps), **kw)
    if True:
        assert torch.equal(ttnn.to_torch(o.cpu().to(RM)), ttnn.to_torch(ttnn.repeat(x, list(reps), **kw).cpu().to(RM)))
    print(
        f"PROBE {name:26s} stock {s_ns:8.0f} | b2r1 {res[0]/s_ns:.2f} b2r2 {res[1]/s_ns:.2f} forced_r1 {res[2]/s_ns:.2f} forced_r2 {res[3]/s_ns:.2f} regime={gen_repeat.__globals__['_plan_report'](x, ttnn.allocate_tensor_on_device(ttnn.Shape([a*b for a,b in zip(shape, reps)]), x.dtype, x.layout, device, o.memory_config()), list(shape), list(reps))['regime']}"
    )
ttnn.device.UnregisterProgramRealtimeProfilerCallback(h)
ttnn.close_device(device)
