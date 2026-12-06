import time, torch, ttnn

device = ttnn.open_device(device_id=0)
x = ttnn.from_torch(torch.ones(1, 3, 2560), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)


def med(fn, n=300):
    s = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        s.append((time.perf_counter() - t) * 1e6)
    s.sort()
    return s[n // 2]


sp = x.spec
try:
    print("T hash spec", med(lambda: hash(x.spec)), hash(sp) == hash(x.spec), sp == x.spec)
except Exception as e:
    print("T spec unhashable", e)
print("T x.spec", med(lambda: x.spec))
print("T memcfg", med(lambda: x.memory_config()))
try:
    print("T hash memcfg", med(lambda: hash(x.memory_config())))
except Exception as e:
    print("T memcfg unhashable", e)
print("T shape tuple", med(lambda: tuple(x.shape)))
print("T dtype", med(lambda: x.dtype))
print("T layout", med(lambda: x.layout))
print("T device", med(lambda: x.device()))
print("T is_on_device", med(lambda: ttnn.is_tensor_storage_on_device(x)))
print("T topo", med(lambda: x.tensor_topology()))
print("T isinstance", med(lambda: isinstance(x, ttnn.Tensor)))
out = ttnn.allocate_tensor_on_device(sp, device)
print("T buffer_address", med(lambda: out.buffer_address()))
ttnn.close_device(device)
