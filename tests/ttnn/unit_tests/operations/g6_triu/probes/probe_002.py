import torch, ttnn

dev = ttnn.open_device(device_id=0)


def desc(t):
    s = f"shape={tuple(t.shape)} pad={tuple(t.padded_shape)} dt={t.dtype} lay={t.layout} st={t.storage_type()}"
    if ttnn.is_tensor_storage_on_device(t):
        mc = t.memory_config()
        s += f" ml={mc.memory_layout} bt={mc.buffer_type} ss={mc.shard_spec}"
    return s


def run(name, x, mk, **kw):
    try:
        t = mk(x)
    except Exception as e:
        print("ERR create", name, str(e).split("\n")[0][:150])
        return
    try:
        r = ttnn.triu(t, **kw)
    except Exception as e:
        print("ERR", name, type(e).__name__, str(e).split("\n")[0][:200])
        return
    got = ttnn.to_torch(r).float()
    ref = torch.triu(x.float(), kw.get("diagonal", 0)) if x.dim() >= 2 else None
    m = (got.shape == ref.shape and torch.equal(got, ref)) if ref is not None else "n/a"
    print("OK", name, desc(r), "match", m, "same_obj", r is t)


torch.manual_seed(0)
for lay in [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
    L = "T" if lay == ttnn.TILE_LAYOUT else "R"
    mk = lambda x, lay=lay: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=lay, device=dev)
    for shp in [
        (37,),
        (5, 7),
        (37, 50),
        (3, 37, 50),
        (2, 3, 37, 50),
        (2, 1, 3, 40, 70),
        (1, 2, 1, 2, 3, 64, 64),
        (1, 1, 1, 32),
        (1, 1, 32, 1),
        (0, 32, 32),
        (2, 0, 32),
        (32, 0),
        (1, 1, 0, 0),
        (1, 1, 64, 64),
    ]:
        x = torch.randn(shp, dtype=torch.bfloat16)
        for d in [0, 3, -5]:
            run(f"{L} shp={shp} d={d}", x, mk, diagonal=d)
    x = torch.randn(64, 64, dtype=torch.bfloat16)
    for d in [10**9, -(10**9), 2**31 - 1, -(2**31), 2**40]:
        run(f"{L} big d={d}", x, mk, diagonal=d)
