import time, ttnn
from ttnn.operations.gen_empty import gen_empty
from ttnn.operations.gen_empty.gen_empty import validate, _check_request

device = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
print("T type", type(ttnn.allocate_tensor_on_device), getattr(ttnn.allocate_tensor_on_device, "__module__", None))
shape = (1, 1, 1, 5120)
mc = ttnn.DRAM_MEMORY_CONFIG


def tm(name, fn, n=2000):
    for _ in range(100):
        fn()
    best = 1e9
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        best = min(best, (time.perf_counter() - t0) / n * 1e6)
    print(f"T {name}: {best:.3f} us")


tm("validate", lambda: validate(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc))
tm("check_request", lambda: _check_request(shape, device, mc))
tm("Shape", lambda: ttnn.Shape(list(shape)))
tm("Shape tuple", lambda: ttnn.Shape(shape))
tm("mc.buffer_type", lambda: mc.buffer_type)
tm("ttnn.BufferType.DRAM", lambda: ttnn.BufferType.DRAM)
tm("isinstance mesh", lambda: isinstance(device, ttnn.MeshDevice))
tm("TensorSpec", lambda: ttnn.TensorSpec(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, buffer_type=ttnn.BufferType.DRAM))
dealloc = ttnn.deallocate
S = ttnn.Shape(list(shape))
tm(
    "bare alloc+dealloc",
    lambda: dealloc(
        ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc)
    ),
)
tm(
    "alloc prebuilt Shape",
    lambda: dealloc(ttnn.allocate_tensor_on_device(S, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc)),
)
try:
    spec = ttnn.TensorSpec(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mc)
except Exception as e:
    print("T specerr", e)
    spec = None
if spec is not None:
    tm("alloc spec prebuilt", lambda: dealloc(ttnn.allocate_tensor_on_device(spec, device)))
    tm("TensorSpec(mc)", lambda: ttnn.TensorSpec(shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, mc))
tm("dealloc-only ref", lambda: None)
tm(
    "gen_empty",
    lambda: dealloc(gen_empty(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)),
)
tm(
    "stock",
    lambda: dealloc(ttnn.empty(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc)),
)
ttnn.close_mesh_device(device)
