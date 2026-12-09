import time, torch, ttnn
from ttnn.operations.gen_empty_like import gen_empty_like
import ttnn.operations.gen_empty_like.gen_empty_like as m

dev = ttnn.open_device(device_id=0)
x = ttnn.from_torch(
    torch.randn((1, 1, 1, 5120), dtype=torch.bfloat16),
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
t("[validate", lambda: m.validate(x))
t("[x.spec", lambda: x.spec)
t("[storage", lambda: x.storage_type())
t("[rank", lambda: spec.shape.rank)
t("[mem", lambda: spec.memory_config)
t("[4 enums", lambda: (spec.dtype, spec.layout, mem.buffer_type, mem.memory_layout))
t("[ids", lambda: (id(spec.dtype), id(spec.layout), id(mem.buffer_type), id(mem.memory_layout)))
t("[x.device", lambda: x.device())
t("[spec.tile", lambda: spec.tile)
t("[x.logical_volume", lambda: x.logical_volume())
ttnn.close_device(dev)
