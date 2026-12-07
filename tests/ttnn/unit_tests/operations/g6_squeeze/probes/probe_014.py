import torch, ttnn

dev = ttnn.open_device(device_id=0)


def desc(t):
    try:
        ba = t.buffer_address()
    except Exception:
        ba = None
    return f"shape={tuple(t.shape)} pad={tuple(t.padded_shape)} {t.dtype} {t.layout} st={t.storage_type()} ba={ba}"


def run(shape, dim, layout, dtype=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG, device=True, nodim=False):
    tt = torch.randn(shape).to(torch.float32) if shape != () else torch.randn(())
    try:
        x = ttnn.from_torch(
            tt, dtype=dtype, layout=layout, device=dev if device else None, memory_config=mc if device else None
        )
    except Exception as e:
        print("FROM_TORCH FAIL", shape, layout, dtype, type(e).__name__, str(e)[:100])
        return
    try:
        o = ttnn.squeeze(x) if nodim else ttnn.squeeze(x, dim)
    except Exception as e:
        print(f"{shape} dim={dim} {layout} {dtype}: RAISE {type(e).__name__}: {str(e).splitlines()[0][:150]}")
        return
    view = device and o.buffer_address() == x.buffer_address()
    print(
        f"{shape} dim={'none' if nodim else dim} {layout} {dtype}: in[{desc(x)}] -> out[{desc(o)}] view={view} mc_same={o.memory_config()==x.memory_config() if device else None}"
    )


R, T = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
for L in (R, T):
    for s, d in [
        ((), 0),
        ((), -1),
        ((1,), 0),
        ((19,), 0),
        ((1, 19), 0),
        ((1, 1, 1, 30), 2),
        ((1, 1, 1, 30), -1),
        ((1, 1, 1, 256), -1),
        ((3, 50, 1, 1, 768), -2),
        ((1, 32, 1, 64), 2),
        ((2, 30, 1), 2),
        ((2, 30, 1), -1),
        ((4, 1, 64), 1),
        ((1, 64, 1), 2),
        ((5, 1), 1),
        ((1, 1), [0, 1]),
        ((1, 1, 1, 256), [0, 1]),
        ((1, 1, 1, 256), []),
        ((1, 1, 1, 256), [4]),
        ((1, 1, 1, 256), [0, 0]),
        ((1, 1, 1, 256), [0, -4]),
        ((2, 3), 0),
        ((2, 3), [0, 1]),
        ((1, 2, 1, 3, 1, 1), None),
        ((1, 1, 1, 1, 1, 1, 1, 32), 0),
        ((0, 1, 32), 1),
        ((1, 0, 32), 0),
        ((2, 0, 1), 2),
    ]:
        run(s, d, L)
    run((1, 2, 1, 3, 1), None, L, nodim=True)
    run((1,), None, L, nodim=True)
    run((), None, L, nodim=True)
print("--- dtypes")
for dt in (ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.uint8):
    for L in (R, T):
        run((1, 2, 32, 64), 0, L, dtype=dt)
        run((2, 64, 1), 2, L, dtype=dt)
print("--- L1 / host")
run((1, 2, 32, 64), 0, T, mc=ttnn.L1_MEMORY_CONFIG)
run((2, 64, 1), 2, T, mc=ttnn.L1_MEMORY_CONFIG)
run((2, 64, 1), 2, R, mc=ttnn.L1_MEMORY_CONFIG)
run((1, 2, 32, 64), 0, T, device=False)
run((2, 64, 1), 2, T, device=False)
run((2, 64, 1), 2, R, device=False)
x = ttnn.from_torch(torch.randn(1, 2, 32, 64), dtype=ttnn.bfloat16, layout=T, device=dev)
for kw in ("output_tensor", "out", "memory_config", "queue_id"):
    try:
        ttnn.squeeze(x, 0, **{kw: x})
        print(kw, "accepted")
    except Exception as e:
        print(kw, "RAISE", type(e).__name__, str(e)[:120])
try:
    print(desc(ttnn.squeeze(x, dim=0)), "kw dim ok")
except Exception as e:
    print("dim kw", type(e).__name__, e)
try:
    print(desc(ttnn.squeeze(input_tensor=x, dim=0)), "kw input ok")
except Exception as e:
    print("input kw", type(e).__name__, e)
try:
    print(desc(ttnn.squeeze(x, (0,))), "tuple ok")
except Exception as e:
    print("tuple", type(e).__name__, e)
try:
    print(desc(ttnn.squeeze(x, 0.0)), "float ok")
except Exception as e:
    print("float", type(e).__name__, str(e)[:100])
ttnn.close_device(dev)
