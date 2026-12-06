import time, ttnn
from ttnn.operations.g6_zeros import g6_zeros
from ttnn.operations.g6_zeros import g6_zeros as m
import sys

mod = sys.modules["ttnn.operations.g6_zeros.g6_zeros"]
d = ttnn.open_device(device_id=0)
d.enable_program_cache()
shape = [1, 3, 2560]


def T(name, f, n=500):
    for _ in range(5):
        f()
    t0 = time.perf_counter()
    for _ in range(n):
        f()
    ttnn.synchronize_device(d)
    print("STEP", name, (time.perf_counter() - t0) / n * 1e6)


mc = ttnn.DRAM_MEMORY_CONFIG
T("validate", lambda: mod.validate(shape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=d))
T("plan_inputs", lambda: mod._plan_inputs(tuple(shape), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, d, mc))
T("grid", lambda: d.compute_with_storage_grid_size())
T("num_banks", lambda: mod.num_banks(d, mc.buffer_type))
T("str(mc)", lambda: str(mc))
T(
    "alloc+dealloc",
    lambda: ttnn.deallocate(
        ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, d, mc)
    ),
)


def stamp():
    o = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, d, mc)
    mod._stamp_1d_topology(o)
    ttnn.deallocate(o)


T("alloc+stamp", stamp)
T("full", lambda: ttnn.deallocate(g6_zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=d)))
key = list(mod._DESCRIPTOR_CACHE.keys())[0]
desc = mod._DESCRIPTOR_CACHE[key]


def go():
    o = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, d, mc)
    ttnn.generic_op([o], desc)
    ttnn.deallocate(o)


T("alloc+generic_op (no patch)", go)


def go2():
    o = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, d, mc)
    w = desc.kernels[0]
    w.common_runtime_args = [o.buffer_address()]
    desc.kernels = [w]
    ttnn.generic_op([o], desc)
    ttnn.deallocate(o)


T("alloc+patch+generic_op", go2)
import cProfile, pstats

cProfile.run(
    "for _ in range(300): ttnn.deallocate(g6_zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=d))",
    "/tmp/g6z.prof",
)
pstats.Stats("/tmp/g6z.prof").sort_stats("tottime").print_stats(18)
ttnn.close_device(d)
