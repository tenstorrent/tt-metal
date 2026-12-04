import torch, ttnn, importlib

m = importlib.import_module("ttnn.operations.g6_slice.g6_slice")
dev = ttnn.open_device(device_id=0)
x = ttnn.from_torch(torch.randn(1, 1, 64, 64).to(torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=dev)
x3 = ttnn.from_torch(torch.randn(1, 224, 5120).to(torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=dev)


def bt(v, dt=ttnn.uint32):
    return ttnn.from_torch(torch.tensor(v, dtype=torch.int32), dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)


cases = {
    "slice_dim_with_list": lambda f: f(x, [0, 0, 0, 0], [1, 1, 64, 64], slice_dim=2),
    "slice_dim_nd_with_list": lambda f: f(x, [0, 0, 0, 0], [1, 1, 64, 64], slice_dim=2, num_devices=2),
    "steps_with_tensor": lambda f: f(x3, bt([0, 0, 0]), bt([0, 0, 0]), [1, 1, 1], slice_dim=1, num_devices=7),
    "nd_missing": lambda f: f(x3, bt([0, 0, 0]), bt([0, 0, 0]), slice_dim=1),
    "sd_missing": lambda f: f(x3, bt([0, 0, 0]), bt([0, 0, 0]), num_devices=7),
    "begins_int32": lambda f: f(x3, bt([0, 0, 0], ttnn.int32), bt([0, 0, 0], ttnn.int32), slice_dim=1, num_devices=7),
    "begins_wrong_shape": lambda f: f(x3, bt([0, 0, 0, 0]), bt([0, 0, 0, 0]), slice_dim=1, num_devices=7),
    "sd_too_large": lambda f: f(x3, bt([0, 0, 0]), bt([0, 0, 0]), slice_dim=3, num_devices=7),
    "nd_not_divide": lambda f: f(x3, bt([0, 0, 0]), bt([0, 0, 0]), slice_dim=1, num_devices=5),
    "host_input": lambda f: f(
        ttnn.from_torch(torch.randn(1, 1, 64, 64).to(torch.bfloat16), layout=ttnn.TILE_LAYOUT),
        [0, 0, 0, 0],
        [1, 1, 32, 64],
    ),
}
for name, fn in cases.items():
    res = []
    for label, f in (("stock", ttnn.slice), ("g6", m.g6_slice)):
        try:
            o = fn(f)
            res.append(f"{label}: shape {list(o.shape)}")
        except Exception as e:
            res.append(f"{label}: {type(e).__name__}: {str(e).splitlines()[0][:150]}")
    print("CASE", name)
    [print("  ", r) for r in res]
ttnn.close_device(dev)
