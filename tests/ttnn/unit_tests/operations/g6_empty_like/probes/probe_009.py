import time, torch, ttnn

dev = ttnn.open_device(device_id=0)
x = ttnn.from_torch(
    torch.randn((1, 1, 1, 5120), dtype=torch.bfloat16),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
x2 = ttnn.from_torch(
    torch.randn((1, 1, 1, 5120), dtype=torch.bfloat16),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
x3 = ttnn.from_torch(
    torch.randn((1, 1, 1, 4096), dtype=torch.bfloat16),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
x4 = ttnn.from_torch(
    torch.randn((1, 1, 1, 5120), dtype=torch.bfloat16),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.L1_MEMORY_CONFIG,
)
a, b, c, d = x.spec, x2.spec, x3.spec, x4.spec
print("[hash", hash(a), hash(b), hash(x.spec), hash(c), hash(d))
print("[eq", a == b, a == c, a == d, type(a).__eq__, type(a).__hash__)
dt = ttnn.bfloat16
print(
    "[value_",
    dt._value_,
    type(dt._value_),
    ttnn.TILE_LAYOUT._value_,
    ttnn.BufferType.DRAM._value_,
    ttnn.TensorMemoryLayout.INTERLEAVED._value_,
)


def t(label, fn, n=20000):
    s = []
    for _ in range(n):
        q = time.perf_counter_ns()
        fn()
        s.append(time.perf_counter_ns() - q)
    s.sort()
    print(f"{label}: {s[n//2]}")


spec = a
mem = spec.memory_config
t("[noop", lambda: None)
t("[a==b", lambda: a == b)
t("[_value_ x4", lambda: (spec.dtype._value_, spec.layout._value_, mem.buffer_type._value_, mem.memory_layout._value_))
t("[enums x4", lambda: (spec.dtype, spec.layout, mem.buffer_type, mem.memory_layout))
t("[ids x4", lambda: (id(spec.dtype), id(spec.layout), id(mem.buffer_type), id(mem.memory_layout)))
ttnn.close_device(dev)
