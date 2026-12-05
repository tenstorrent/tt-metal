import time, ttnn

mc = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(9, 3))}),
        [32, 512],
        ttnn.ShardOrientation.ROW_MAJOR,
    ),
)
sp = mc.shard_spec
sp.shape = [64, 256]
print("T after mutate copy:", list(mc.shard_spec.shape))
try:
    mc.shard_spec.shape = [64, 256]
    print("T after direct mutate:", list(mc.shard_spec.shape))
except Exception as e:
    print("T direct mutate err", e)
shape = (1, 1, 32, 20480)


def tm(name, fn, n=5000):
    for _ in range(200):
        fn()
    best = 1e9
    for _ in range(7):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        best = min(best, (time.perf_counter() - t0) / n * 1e6)
    print(f"T {name}: {best:.3f} us")


tm("hash mc", lambda: hash(mc))
d = {(mc, shape): "width_sharded"}
tm("dict get", lambda: d.get((mc, shape)))
C = ttnn.CONFIG
tm("cfg3", lambda: C.enable_fast_runtime_mode and not C.enable_comparison_mode and not C.enable_logging)
tm("is_rec", lambda: ttnn.graph.is_python_io_recording_enabled())
tm("sp.shape unpack", lambda: tuple(sp.shape))
