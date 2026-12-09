import time, torch, ttnn
from ttnn.operations.gen_empty_like.gen_empty_like import _memory_string

dev = ttnn.open_device(device_id=0)
x = ttnn.from_torch(
    torch.randn((1, 1, 1, 5120), dtype=torch.bfloat16),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)


def med(fn, n=5000):
    ts = []
    for _ in range(n):
        t = time.perf_counter_ns()
        fn()
        ts.append(time.perf_counter_ns() - t)
    ts.sort()
    return ts[n // 2]


mc = x.memory_config()
sp = x.spec
items = {
    "is_on_device": lambda: ttnn.is_tensor_storage_on_device(x),
    "storage_type": lambda: x.storage_type(),
    "shape": lambda: x.shape,
    "len_shape": lambda: len(x.shape),
    "rank": lambda: x.shape.rank,
    "tuple_shape": lambda: tuple(int(d) for d in x.shape),
    "dtype": lambda: x.dtype,
    "layout": lambda: x.layout,
    "memory_config": lambda: x.memory_config(),
    "mem_string": lambda: _memory_string(mc),
    "mc_buffer_type": lambda: mc.buffer_type,
    "mc_memory_layout": lambda: mc.memory_layout,
    "spec": lambda: x.spec,
    "spec_mc": lambda: sp.memory_config,
    "spec_dtype": lambda: sp.dtype,
    "spec_layout": lambda: sp.layout,
    "spec_shape": lambda: sp.shape,
    "is_sharded": lambda: x.is_sharded(),
}
for k, f in items.items():
    print(f"{k}={med(f)}")
ttnn.close_device(dev)
