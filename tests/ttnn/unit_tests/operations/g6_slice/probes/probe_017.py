import time, torch, ttnn, importlib

m = importlib.import_module("ttnn.operations.g6_slice.g6_slice")
G = importlib.import_module("ttnn.operations.g6_slice.g6_slice_gather")
dev = ttnn.open_device(device_id=0)
x = ttnn.from_torch(torch.randn(1, 128, 4160), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
s, e = [0, 0, 0], [1, 128, 2560]


def t(name, f, n=2000):
    f()
    a = time.perf_counter()
    for _ in range(n):
        f()
    print("T", name, round((time.perf_counter() - a) / n * 1e6, 2))


t("memory_config()", lambda: x.memory_config())
t("mc ==", lambda: x.memory_config() == x.memory_config())
t("shape list", lambda: [int(d) for d in x.shape])
t("is_on_device", lambda: ttnn.is_tensor_storage_on_device(x))
t("output_memory_config", lambda: G.output_memory_config(x, [1, 128, 2560], None))
t("native_rejections", lambda: m._native_rejections(x, [0, 0, 0], [1, 1, 1], [1, 128, 2560], x.memory_config(), False))
t("fast_ok", lambda: m._fast_path_axes_ok(x, [0, 0, 0], [1, 1, 1], [1, 128, 2560]))
t("identity", lambda: m.stock_slice_is_identity(x, s, e, None))
t("validate", lambda: m.validate(x, s, e))
t("dtype", lambda: x.dtype)
t("layout", lambda: x.layout)
t("isinstance Tensor", lambda: isinstance(s, ttnn.Tensor))
ttnn.close_device(dev)
