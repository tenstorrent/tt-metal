import time, torch, ttnn
from ttnn.operations.g6_zeros_like import g6_zeros_like
from ttnn.operations.g6_zeros_like import g6_zeros_like as M
import importlib

mod = importlib.import_module("ttnn.operations.g6_zeros_like.g6_zeros_like")
pd = importlib.import_module("ttnn.operations.g6_zeros_like.g6_zeros_like_program_descriptor")
device = ttnn.open_device(device_id=0)
x = ttnn.from_torch(torch.ones(1, 3, 2560), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)


def med(fn, n=200):
    s = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        s.append((time.perf_counter() - t) * 1e6)
    s.sort()
    return s[n // 2]


g6_zeros_like(x)
ttnn.synchronize_device(device)
form = mod.output_form(x)
print("T validate", med(lambda: mod.validate(x)))
print("T output_spec", med(lambda: mod.output_spec(x, form)))
spec = mod.output_spec(x, form)
print("T alloc", med(lambda: ttnn.allocate_tensor_on_device(spec, device)))
out = ttnn.allocate_tensor_on_device(spec, device)
print("T topo", med(lambda: out.update_tensor_topology(x.tensor_topology())))
print("T num_pages", med(lambda: out.buffer_num_pages()))
print("T cache_key", med(lambda: pd.cache_key(out)))
print("T get_desc", med(lambda: pd.get_program_descriptor(out)))
d = pd.get_program_descriptor(out)
print("T generic_op", med(lambda: ttnn.generic_op([out], d)))
ttnn.synchronize_device(device)
print("T sync_idle", med(lambda: ttnn.synchronize_device(device)))
print("T full_nosync", med(lambda: g6_zeros_like(x)))
ttnn.synchronize_device(device)


def ws():
    g6_zeros_like(x)
    ttnn.synchronize_device(device)


print("T full_sync", med(ws))


def ns():
    ttnn.zeros_like(x)
    ttnn.synchronize_device(device)


print("T stock_sync", med(ns))
print("T stock_nosync", med(lambda: ttnn.zeros_like(x)))
ttnn.close_device(device)
