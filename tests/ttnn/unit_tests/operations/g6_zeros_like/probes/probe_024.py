import time, torch, ttnn
from ttnn.operations.g6_zeros_like import g6_zeros_like
from ttnn.operations.g6_zeros_like import g6_zeros_like_program_descriptor as pd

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


g6_zeros_like(x, optional_tensor=o)
ttnn.synchronize_device(device)
prog = pd.get_cached_program(o)
print("T descriptor_for", med(lambda: prog.descriptor_for(o)))
d = prog.descriptor_for(o)
print("T generic_op", med(lambda: ttnn.generic_op([o], d)))
w = prog._writer
print("T set_crta", med(lambda: setattr(w, "common_runtime_args", [o.buffer_address()])))
print("T PD()", med(lambda: ttnn.ProgramDescriptor(kernels=[w], semaphores=[], cbs=prog._cbs)))
ttnn.close_device(device)
