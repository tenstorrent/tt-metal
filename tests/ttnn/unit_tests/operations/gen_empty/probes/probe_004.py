import time, ttnn
from ttnn import decorators

device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
shape = (1, 1, 1, 5120)
mc = ttnn.DRAM_MEMORY_CONFIG
print("T TRACE_ALLOC_TRACKING", decorators.TRACE_ALLOC_TRACKING)


def tm(name, fn, n=3000):
    for _ in range(200):
        fn()
    best = 1e9
    for _ in range(7):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        best = min(best, (time.perf_counter() - t0) / n * 1e6)
    print(f"T {name}: {best:.3f} us")


dealloc = ttnn.deallocate
raw = ttnn.allocate_tensor_on_device.function
print("T raw", raw)
bf, tl = ttnn.bfloat16, ttnn.TILE_LAYOUT
Shape = ttnn.Shape
tm("wrapped 5arg", lambda: dealloc(ttnn.allocate_tensor_on_device(Shape(shape), bf, tl, device, mc)))
tm("raw 5arg", lambda: dealloc(raw(Shape(shape), bf, tl, device, mc)))
tm("raw 5arg list", lambda: dealloc(raw(Shape(list(shape)), bf, tl, device, mc)))
TS = ttnn.TensorSpec
tm("raw spec", lambda: dealloc(raw(TS(shape, bf, tl, mc), device)))
tm("wrapped spec", lambda: dealloc(ttnn.allocate_tensor_on_device(TS(shape, bf, tl, mc), device)))
tm("is_rec", lambda: ttnn.graph.is_python_io_recording_enabled())
C = ttnn.CONFIG
tm("cfg", lambda: (not C.enable_fast_runtime_mode) or C.enable_comparison_mode or C.enable_logging)
d2 = ttnn._ttnn.deallocate if hasattr(ttnn._ttnn, "deallocate") else None
print("T dealloc type", type(dealloc))
tm(
    "raw 5arg rawdealloc",
    lambda: dealloc.function(raw(Shape(shape), bf, tl, device, mc)) if hasattr(dealloc, "function") else None,
)
ttnn.close_mesh_device(device)
