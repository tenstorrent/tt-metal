import csv, os, torch, ttnn
from ttnn.operations.g6_untilize import g6_untilize

LOG = os.path.join(os.environ["TT_METAL_HOME"], "generated/profiler/.logs/profile_log_device.csv")
FREQ = 1.35  # cycles per ns


def durations():
    per = {}
    with open(LOG) as f:
        next(f)
        for row in csv.DictReader(f, skipinitialspace=True):
            z = row["zone name"]
            if not z.endswith("-KERNEL"):
                continue
            rid = int(row["run host ID"])
            t = int(row["time[cycles since reset]"])
            lo, hi = per.get(rid, (None, None))
            if row["type"] == "ZONE_START":
                lo = t if lo is None else min(lo, t)
            else:
                hi = t if hi is None else max(hi, t)
            per[rid] = (lo, hi)
    return per


def hs(cores, shard):
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cores - 1, 0))}),
            shard,
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )


def ws(cores, shard):
    return ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cores - 1, 0))}),
            shard,
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )


CASES = [
    ("p1_u32_1x1x32x128_dram", (1, 1, 32, 128), ttnn.uint32, ttnn.DRAM_MEMORY_CONFIG, {}),
    ("u32_1x1x1024x1024_dram", (1, 1, 1024, 1024), ttnn.uint32, ttnn.DRAM_MEMORY_CONFIG, {}),
    ("i32_1x1x256x2048_dram", (1, 1, 256, 2048), ttnn.int32, ttnn.DRAM_MEMORY_CONFIG, {}),
    ("f32_2x3x256x512_dram", (2, 3, 256, 512), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG, {}),
    ("bf16_1x1x32x128_dram", (1, 1, 32, 128), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, {}),
    ("bf16_4x4x256x512_dram", (4, 4, 256, 512), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, {}),
    ("bf16_1x1x2048x2048_dram", (1, 1, 2048, 2048), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, {}),
    ("bf16_1x1x32x8192_dram", (1, 1, 32, 8192), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, {}),
    ("bf16_2x3x50x70_dram", (2, 3, 50, 70), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, {}),
    ("bfp8_2x2x256x512_dram", (2, 2, 256, 512), ttnn.bfloat8_b, ttnn.DRAM_MEMORY_CONFIG, {}),
    ("bf16_1x1x1024x1024_l1", (1, 1, 1024, 1024), ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG, {}),
    ("bf16_hs8_1024x512", (1, 1, 1024, 512), ttnn.bfloat16, hs(8, [128, 512]), {}),
    ("bf16_ws8_256x1024", (1, 1, 256, 1024), ttnn.bfloat16, ws(8, [256, 128]), {}),
    (
        "bf16_dram_to_hs8",
        (1, 1, 1024, 512),
        ttnn.bfloat16,
        ttnn.DRAM_MEMORY_CONFIG,
        {"memory_config": hs(8, [128, 512])},
    ),
    ("u32_hs8_1024x512", (1, 1, 1024, 512), ttnn.uint32, hs(8, [128, 512]), {}),
]
dev = ttnn.open_device(device_id=0)
labels = []
for name, shape, dtype, mc, kw in CASES:
    if dtype in (ttnn.uint32, ttnn.int32):
        x = torch.randint(0, 2**31 - 1, shape, dtype=torch.int32)
    else:
        x = torch.randn(shape, dtype=torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32)
    t = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
    for impl, fn in (("stock", ttnn.untilize), ("g6", g6_untilize)):
        for i in range(4):
            o = fn(t, **kw)
            ttnn.synchronize_device(dev)
            o.deallocate()
            labels.append((name, impl, i))
    t.deallocate()
ttnn.ReadDeviceProfiler(dev)
ttnn.close_device(dev)
per = durations()
rids = sorted(per)
print("AB programs", len(rids), "calls", len(labels))
res = {}
for rid, (name, impl, i) in zip(rids[-len(labels) :], labels):
    if i == 0:
        continue  # first call compiles; device time has no warm-up, but keep it out anyway
    lo, hi = per[rid]
    res.setdefault((name, impl), []).append((hi - lo) / FREQ)
for name, *_ in CASES:
    st = sorted(res[(name, "stock")])[1]
    g = sorted(res[(name, "g6")])[1]
    print(
        "AB %-26s stock %8.0f ns  g6 %8.0f ns  ratio %.2f  (g6 runs %s)"
        % (name, st, g, g / st, [round(v) for v in res[(name, "g6")]])
    )
