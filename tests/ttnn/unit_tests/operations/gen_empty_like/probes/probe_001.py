import time, torch, ttnn
from ttnn.operations.gen_empty_like import gen_empty_like, validate
from eval.sharding import auto_shard_config

dev = ttnn.open_device(device_id=0)
cases = {
    "c1": ((1, 1, 1, 5120), "D"),
    "c2": ((1, 8, 1, 1280), "D"),
    "c3": ((1, 1, 16, 5120), "D"),
    "c4": ((1, 1, 32, 20480), "S"),
}


def med(fn, n=2000):
    ts = []
    for _ in range(n):
        t = time.perf_counter_ns()
        r = fn()
        ts.append(time.perf_counter_ns() - t)
        if r is not None:
            ttnn.deallocate(r)
    ts.sort()
    return ts[n // 2]


for name, (shape, m) in cases.items():
    mc = (
        ttnn.DRAM_MEMORY_CONFIG
        if m == "D"
        else auto_shard_config(
            shape, ttnn.ShardStrategy.WIDTH, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev
        )
    )
    x = ttnn.from_torch(
        torch.randn(shape, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=mc,
    )
    for _ in range(200):
        ttnn.deallocate(gen_empty_like(x))
    op = med(lambda: gen_empty_like(x))
    stock = med(lambda: ttnn.empty_like(x))
    raw = med(lambda: ttnn.allocate_tensor_on_device(x.spec, x.device()))
    val = med(lambda: validate(x))
    spec = med(lambda: (x.spec, None)[1])
    devq = med(lambda: (x.device(), None)[1])
    print(
        f"{name}: op={op}ns stock_empty_like={stock}ns raw_alloc={raw}ns validate={val}ns spec={spec}ns device()={devq}ns op/stock={op/stock:.2f} op/raw={op/raw:.2f}"
    )
ttnn.close_device(dev)
