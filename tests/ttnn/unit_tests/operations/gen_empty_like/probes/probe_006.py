import time, torch, ttnn

dev = ttnn.open_device(device_id=0)
shape = (1, 1, 32, 20480)
x = ttnn.from_torch(
    torch.randn(shape, dtype=torch.bfloat16),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
spec = x.spec
mem = spec.memory_config


def t(label, fn, n=20000):
    try:
        s = []
        for _ in range(n):
            a = time.perf_counter_ns()
            fn()
            s.append(time.perf_counter_ns() - a)
        s.sort()
        print(f"{label}: {s[n//2]}")
    except Exception as e:
        print(label, "ERR", e)


print(
    "[types",
    type(spec.dtype).__mro__,
    type(x.storage_type()).__mro__,
    type(mem.buffer_type).__mro__,
    type(mem.memory_layout).__mro__,
    type(spec.layout).__mro__,
)
print(
    "[same obj?",
    spec.dtype is spec.dtype,
    x.storage_type() is x.storage_type(),
    mem.buffer_type is mem.buffer_type,
    mem.memory_layout is mem.memory_layout,
    spec.layout is spec.layout,
)
t("[noop", lambda: None)
t("[dtype.value", lambda: spec.dtype.value)
t("[dtype is", lambda: spec.dtype is spec.dtype)
t("[storage.value", lambda: x.storage_type().value)
t("[x.shape.rank", lambda: x.shape.rank)
t("[len(x.shape)", lambda: len(x.shape))
k = (spec.dtype, spec.layout, mem.buffer_type, mem.memory_layout)
de = {k: None}
t("[dict enum key lookup (fresh)", lambda: de[(spec.dtype, spec.layout, mem.buffer_type, mem.memory_layout)])
t("[tuple build only", lambda: (spec.dtype, spec.layout, mem.buffer_type, mem.memory_layout))
t("[hash dtype", lambda: hash(spec.dtype))
t("[hash layout", lambda: hash(spec.layout))
t("[hash bt", lambda: hash(mem.buffer_type))
t("[hash ml", lambda: hash(mem.memory_layout))
DEV = ttnn.StorageType.DEVICE
t("[storage== cached", lambda: x.storage_type() == DEV)
t("[storage is cached", lambda: x.storage_type() is DEV)
print("[dir spec", [a for a in dir(spec) if not a.startswith("__")])
print("[dir mem", [a for a in dir(mem) if not a.startswith("__")])
print("[dir x", [a for a in dir(x) if not a.startswith("__")])
ttnn.close_device(dev)
