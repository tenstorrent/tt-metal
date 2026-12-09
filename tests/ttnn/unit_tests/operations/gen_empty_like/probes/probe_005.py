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
    s = []
    for _ in range(n):
        a = time.perf_counter_ns()
        fn()
        s.append(time.perf_counter_ns() - a)
    s.sort()
    print(f"{label}: {s[n//2]}")


t("[noop", lambda: None)
t("[int(dtype)", lambda: int(spec.dtype))
t("[dtype.value", lambda: spec.dtype.value)
t("[dtype is", lambda: spec.dtype is spec.dtype)
print(
    "[same obj?",
    spec.dtype is spec.dtype,
    x.storage_type() is x.storage_type(),
    type(spec.dtype),
    type(spec.dtype).__mro__,
)
t("[storage.value", lambda: x.storage_type().value)
t("[int(storage)", lambda: int(x.storage_type()))
t("[shape.rank", lambda: spec.shape.rank)
t("[x.shape.rank", lambda: x.shape.rank)
t("[len(x.shape)", lambda: len(x.shape))
t("[x.logical_shape", lambda: x.logical_shape())
t("[tuple key ints", lambda: (int(spec.dtype), int(spec.layout), int(mem.buffer_type), int(mem.memory_layout)))
d = {(int(spec.dtype), int(spec.layout), int(mem.buffer_type), int(mem.memory_layout)): None}
k = (spec.dtype, spec.layout, mem.buffer_type, mem.memory_layout)
de = {k: None}
t("[dict enum key lookup (fresh)", lambda: de[(spec.dtype, spec.layout, mem.buffer_type, mem.memory_layout)])
t("[dict int key lookup", lambda: d[(int(spec.dtype), int(spec.layout), int(mem.buffer_type), int(mem.memory_layout))])
t(
    "[dict value key lookup",
    lambda: d[(spec.dtype.value, spec.layout.value, mem.buffer_type.value, mem.memory_layout.value)],
)
DEV = ttnn.StorageType.DEVICE
DEVV = int(DEV)
t("[storage== cached", lambda: x.storage_type() == DEV)
t("[int(storage)== int", lambda: int(x.storage_type()) == DEVV)
t("[storage.value== int", lambda: x.storage_type().value == DEVV)
print("[dir spec", [a for a in dir(spec) if not a.startswith("__")])
print("[dir mem", [a for a in dir(mem) if not a.startswith("__")])
print("[dir x", [a for a in dir(x) if not a.startswith("__")])
ttnn.close_device(dev)
