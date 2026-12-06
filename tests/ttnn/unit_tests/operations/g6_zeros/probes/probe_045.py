import time, sys, ttnn
from ttnn.operations.g6_zeros import g6_zeros

mod = sys.modules["ttnn.operations.g6_zeros.g6_zeros"]
d = ttnn.open_device(device_id=0)
d.enable_program_cache()
shape = [1, 3, 2560]


def T(name, f, n=1000):
    for _ in range(5):
        f()
    ttnn.synchronize_device(d)
    t0 = time.perf_counter()
    for _ in range(n):
        f()
    ttnn.synchronize_device(d)
    print("STEP", name, round((time.perf_counter() - t0) / n * 1e6, 2))


mc = ttnn.DRAM_MEMORY_CONFIG
S = ttnn.Shape(shape)
raw_alloc = ttnn._ttnn.operations.core.allocate_tensor_on_device
raw_gen = ttnn._ttnn.operations.generic.generic_op
T("ours full", lambda: ttnn.deallocate(g6_zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=d)))
T("stock", lambda: ttnn.deallocate(ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=d)))
T(
    "alloc+dealloc",
    lambda: ttnn.deallocate(ttnn.allocate_tensor_on_device(S, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, d, mc)),
)
T("rawalloc+dealloc", lambda: ttnn.deallocate(raw_alloc(S, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, d, mc)))
T(
    "rawalloc+rawdealloc",
    lambda: ttnn._ttnn.operations.core.deallocate(raw_alloc(S, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, d, mc)),
)
e = next(iter(mod._CALL_CACHE.values()))
desc, w = e[5], e[6]
o = ttnn.allocate_tensor_on_device(S, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, d, mc)
T("generic_op same tensor", lambda: ttnn.generic_op([o], desc))
T("raw generic_op same tensor", lambda: raw_gen([o], desc))


def patch():
    w.common_runtime_args = [o.buffer_address()]
    desc.kernels = [w]


T("patch", patch)
T("update_topology", lambda: o.update_tensor_topology(e[4]))
T("cache key", lambda: mod._call_key(shape, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, d, None))
ttnn.close_device(d)
