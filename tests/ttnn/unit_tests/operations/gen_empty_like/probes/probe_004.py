import time, torch, ttnn
from eval.sharding import auto_shard_config

dev = ttnn.open_device(device_id=0)
shape = (1, 1, 32, 20480)
mc = auto_shard_config(shape, ttnn.ShardStrategy.WIDTH, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
for name, m in [("dram", ttnn.DRAM_MEMORY_CONFIG), ("l1ws", mc)]:
    x = ttnn.from_torch(
        torch.randn(shape, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=m,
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
        print(f"[{name}] {label}: {s[n//2]}")

    t("noop", lambda: None)
    t("is_on_device", lambda: ttnn.is_tensor_storage_on_device(x))
    t("storage_type", lambda: x.storage_type())
    t("storage_type==", lambda: x.storage_type() == ttnn.StorageType.DEVICE)
    t("x.spec", lambda: x.spec)
    t("spec.shape", lambda: spec.shape)
    t("spec.shape.rank", lambda: spec.shape.rank)
    t("len(spec.shape)", lambda: len(spec.shape))
    t("x.shape", lambda: x.shape)
    t("spec.memory_config", lambda: spec.memory_config)
    t("x.memory_config()", lambda: x.memory_config())
    t("spec.dtype", lambda: spec.dtype)
    t("x.dtype", lambda: x.dtype)
    t("spec.layout", lambda: spec.layout)
    t("mem.buffer_type", lambda: mem.buffer_type)
    t("mem.memory_layout", lambda: mem.memory_layout)
    t("x.device()", lambda: x.device())
    try:
        t("hash(spec)", lambda: hash(spec))
    except Exception as e:
        print(f"[{name}] hash spec err {e}")
    try:
        t("hash(mem)", lambda: hash(mem))
    except Exception as e:
        print(f"[{name}] hash mem err {e}")
    try:
        t("hash(x.dtype)", lambda: hash(spec.dtype))
    except Exception as e:
        print(f"[{name}] hash dtype err {e}")
    t("is_sharded", lambda: x.is_sharded())
    t("alloc", lambda: ttnn.deallocate(ttnn.allocate_tensor_on_device(spec, dev)), 2000)
    d = x.device()
    t("alloc_dev", lambda: ttnn.deallocate(ttnn.allocate_tensor_on_device(spec, d)), 2000)
    t("alloc_xdev", lambda: ttnn.deallocate(ttnn.allocate_tensor_on_device(x.spec, x.device())), 2000)
    t("empty_like", lambda: ttnn.deallocate(ttnn.empty_like(x)), 2000)
    from ttnn.operations.gen_empty_like import gen_empty_like

    t("op", lambda: ttnn.deallocate(gen_empty_like(x)), 2000)
    t("dealloc only baseline", lambda: None, 10)
ttnn.close_device(dev)
