import time, torch, ttnn

dev = ttnn.open_device(device_id=0)
h = ttnn.from_torch(torch.randn((1, 1, 1, 5120), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
x = ttnn.from_torch(
    torch.randn((1, 1, 1, 5120), dtype=torch.bfloat16),
    dtype=ttnn.bfloat16,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
)
print("[host device()", repr(h.device()), h.storage_type())
try:
    print("[spec==None", x.spec == None)
except Exception as e:
    print("[spec==None ERR", e)


def t(label, fn, n=20000):
    s = []
    for _ in range(n):
        q = time.perf_counter_ns()
        fn()
        s.append(time.perf_counter_ns() - q)
    s.sort()
    print(f"{label}: {s[n//2]}")


D = ttnn.StorageType.DEVICE
t("[noop", lambda: None)
t("[storage is", lambda: x.storage_type() is D)
t("[device is None", lambda: x.device() is None)
ttnn.close_device(dev)
