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
g6_zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=d)
e = next(iter(mod._CALL_CACHE.values()))
desc, w = e[5], e[6]
keep = [ttnn.allocate_tensor_on_device(S, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, d, mc) for _ in range(2)]
i = [0]


def alt_same_addr_patch():
    o = keep[i[0] & 1]
    i[0] += 1
    w.common_runtime_args = [o.buffer_address()]
    desc.kernels = [w]
    ttnn.generic_op([o], desc)


T("alternate 2 tensors (addr changes) + patch + generic", alt_same_addr_patch)


def one():
    o = keep[0]
    w.common_runtime_args = [o.buffer_address()]
    desc.kernels = [w]
    ttnn.generic_op([o], desc)


T("same tensor + patch + generic", one)


def full_no_dealloc_cycle():
    o = ttnn.allocate_tensor_on_device(S, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, d, mc)
    w.common_runtime_args = [o.buffer_address()]
    desc.kernels = [w]
    ttnn.generic_op([o], desc)
    ttnn.deallocate(o)


T("alloc+patch+generic+dealloc", full_no_dealloc_cycle)


def full_nopatch():
    o = ttnn.allocate_tensor_on_device(S, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, d, mc)
    ttnn.generic_op([o], desc)
    ttnn.deallocate(o)


T("alloc+generic+dealloc (no patch)", full_nopatch)
T("g6_zeros", lambda: ttnn.deallocate(g6_zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=d)))
print("STEP ncores", len(desc.kernels[0].runtime_args), desc.cbs[0].total_size)
ttnn.close_device(d)
