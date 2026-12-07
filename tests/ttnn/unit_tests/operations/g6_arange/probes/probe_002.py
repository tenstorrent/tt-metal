import torch, ttnn

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))


def desc(t):
    try:
        on = ttnn.is_tensor_storage_on_device(t)
    except Exception as e:
        on = repr(e)
    s = f"shape={list(t.shape)} padded={list(t.padded_shape)} dtype={t.dtype} layout={t.layout} on_dev={on}"
    if on is True:
        s += f" mc={t.memory_config()}"
    try:
        v = ttnn.to_torch(ttnn.from_device(t) if on is True else t)
        s += f" vals={v.reshape(-1)[:8].tolist()} numel={v.numel()} tshape={list(v.shape)}"
    except Exception as e:
        s += f" to_torch_err={type(e).__name__}:{e}"
    return s


def tryit(name, *a, **k):
    try:
        t = ttnn.arange(*a, **k)
        print(name, "OK", desc(t))
    except Exception as e:
        print(name, "ERR", type(e).__name__, str(e).split("\n")[0][:200])


tryit("defaults3", 0, 10, 3)
tryit("end_only", 10)
tryit("kw_end", end=10)
tryit("kw_all", start=2, end=10, step=2)
tryit("nodev_tile", 0, 10, layout=ttnn.TILE_LAYOUT)
tryit("bf16_dev", 4, 100, 1, device=dev)
tryit("tile_default", 4, 100, 1, device=dev, layout=ttnn.TILE_LAYOUT)
tryit("empty_bf16", 0, 0, 1, device=dev, dtype=ttnn.bfloat16)
tryit("empty_f32_tile", 5, 5, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
tryit("empty_f32_rm", 5, 5, device=dev, dtype=ttnn.float32)
tryit("step0", 0, 10, 0, device=dev)
tryit("wrongsign", 64, 0, 1, device=dev, dtype=ttnn.float32)
tryit("wrongsign_neg", 0, 64, -1, device=dev, dtype=ttnn.float32)
tryit("bool_start", True, 64, device=dev, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
tryit("float_start", 0.0, 64, device=dev, dtype=ttnn.float32)
tryit("float_end", 0, 64.0, device=dev, dtype=ttnn.float32)
tryit("float_step", 0, 64, 1.0, device=dev, dtype=ttnn.float32)
tryit("u32_neg", -1, 31, device=dev, dtype=ttnn.uint32)
tryit("u32_ovf", 2**32 - 1, 2**32 + 1, device=dev, dtype=ttnn.uint32)
tryit("bigint", 0, 2**40, 2**35, device=dev, dtype=ttnn.float32)
tryit("bad_layout", 0, 64, device=dev, dtype=ttnn.float32, layout="tile")
tryit("dev_none_f32", 0, 64, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=None)
for dt in [
    ttnn.bfloat16,
    ttnn.float32,
    ttnn.uint16,
    ttnn.uint32,
    ttnn.int32,
    ttnn.bfloat8_b,
    ttnn.uint8,
    ttnn.bfloat4_b,
]:
    for lay in [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT]:
        tryit(f"{dt}-{lay}", -5, 70, 2, device=dev, dtype=dt, layout=lay)
tryit("L1", 0, 100, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
tryit("L1tile", 0, 100, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG, layout=ttnn.TILE_LAYOUT)
tryit("neg_bf16", 98, 0, -3, device=dev)
tryit("bf16_big", 0, 1000, 1, device=dev)
tryit("u16neg", -3, 5, device=dev, dtype=ttnn.uint16)
tryit("i32neg", -3, 5, device=dev, dtype=ttnn.int32)
ttnn.close_mesh_device(dev)
