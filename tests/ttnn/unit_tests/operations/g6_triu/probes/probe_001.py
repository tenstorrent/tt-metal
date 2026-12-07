import torch, ttnn, traceback

dev = ttnn.open_device(device_id=0)


def desc(t):
    return f"shape={tuple(t.shape)} pad={tuple(t.padded_shape)} dt={t.dtype} lay={t.layout} st={t.storage_type()} mc={t.memory_config() if ttnn.is_tensor_storage_on_device(t) else None}"


def tryit(name, fn):
    try:
        r = fn()
        print("OK", name, desc(r))
        return r
    except Exception as e:
        print("ERR", name, type(e).__name__, str(e).split("\n")[0][:250])


torch.manual_seed(0)
for dt in [
    ttnn.bfloat16,
    ttnn.float32,
    ttnn.bfloat8_b,
    ttnn.bfloat4_b,
    ttnn.uint32,
    ttnn.int32,
    ttnn.uint16,
    ttnn.uint8,
]:
    for lay in [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
        tdt = torch.int32 if dt in (ttnn.uint32, ttnn.int32, ttnn.uint16, ttnn.uint8) else torch.float32
        x = (torch.randint(0, 100, (1, 1, 64, 96)) if tdt == torch.int32 else torch.randn(1, 1, 64, 96)).to(tdt)
        try:
            t = ttnn.from_torch(x, dtype=dt, layout=lay, device=dev)
        except Exception as e:
            print("ERR", f"create {dt} {lay}", str(e).split("\n")[0][:120])
            continue
        r = tryit(f"dt={dt} lay={lay}", lambda: ttnn.triu(t, diagonal=1))
        if r is not None:
            got = ttnn.to_torch(r).to(torch.float32)
            ref = torch.triu(ttnn.to_torch(t).to(torch.float32), 1)
            print("OK   match", torch.equal(got, ref))
