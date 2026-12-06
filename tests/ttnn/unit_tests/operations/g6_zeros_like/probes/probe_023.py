import time, torch, ttnn
from ttnn.operations.g6_zeros_like import g6_zeros_like

device = ttnn.open_device(device_id=0)
x = ttnn.from_torch(torch.ones(1, 3, 2560), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
o = ttnn.from_torch(torch.ones(1, 3, 2560), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)


def med(fn, n=300):
    s = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        s.append((time.perf_counter() - t) * 1e6)
    s.sort()
    return s[n // 2]


g6_zeros_like(x)
ttnn.synchronize_device(device)
print("T ours_nosync_new", med(lambda: g6_zeros_like(x)))
print("T ours_nosync_opt", med(lambda: g6_zeros_like(x, optional_tensor=o)))
print("T stock_nosync_new", med(lambda: ttnn.zeros_like(x)))
print("T stock_nosync_opt", med(lambda: ttnn.zeros_like(x, optional_tensor=o)))
ttnn.synchronize_device(device)
print("T sync_idle", med(lambda: ttnn.synchronize_device(device)))


def a():
    g6_zeros_like(x, optional_tensor=o)
    ttnn.synchronize_device(device)


def b():
    ttnn.zeros_like(x, optional_tensor=o)
    ttnn.synchronize_device(device)


print("T ours_sync_opt", med(a))
print("T stock_sync_opt", med(b))


# 10 back-to-back calls then one sync (model-like stream)
def a10():
    for _ in range(10):
        g6_zeros_like(x, optional_tensor=o)
    ttnn.synchronize_device(device)


def b10():
    for _ in range(10):
        ttnn.zeros_like(x, optional_tensor=o)
    ttnn.synchronize_device(device)


print("T ours_10calls_1sync_per_call", med(a10, 50) / 10)
print("T stock_10calls_1sync_per_call", med(b10, 50) / 10)
ttnn.close_device(device)
