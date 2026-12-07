import torch, ttnn

dev = ttnn.open_device(device_id=0)


def desc(t):
    try:
        mc = t.memory_config() if t.storage_type() == ttnn.StorageType.DEVICE else None
        addr = t.buffer_address() if t.storage_type() == ttnn.StorageType.DEVICE else None
    except Exception as e:
        mc, addr = "?", None
    return f"shape={list(t.shape)} pad={list(t.padded_shape)} {t.dtype} {t.layout} st={t.storage_type()} addr={addr} mc={mc}"


def run(name, x, *a, **k):
    try:
        out = ttnn.chunk(x, *a, **k)
        print("OK", name, "n=", len(out), "in:", desc(x))
        for o in out:
            print("   ", desc(o))
    except Exception as e:
        print("ERR", name, type(e).__name__, str(e).splitlines()[0][:200])


def mk(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mc=ttnn.DRAM_MEMORY_CONFIG, tdt=torch.float32, device=dev):
    t = torch.arange(max(1, int(torch.tensor(shape).prod())) if len(shape) else 1, dtype=tdt)[
        : int(torch.tensor(shape).prod()) if len(shape) else 1
    ].reshape(shape)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=mc)


run("tile aligned c3", mk((1, 1, 32, 2560)), 2, -1)
run("tile nonaligned H", mk((1, 1, 32, 2560)), 2, -2)
run("tile nonaligned W", mk((1, 1, 64, 100)), 3, -1)
run("tile rank1", mk((50,)), 7, 0)
run("rm fp32 L1 rank1", mk((50,), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG), 7, 0)
run("rm fp32 L1 4x3", mk((4, 3), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG), 5, 0)
run("rm bf16 dim-1", mk((4, 6), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT), 3, -1)
run("rm 6d", mk((1, 1, 1, 3, 2, 4), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG), 5, 4)
run("tile 6d", mk((1, 1, 1, 3, 2, 4), ttnn.float32, ttnn.TILE_LAYOUT), 3, 3)
run("chunks1", mk((4, 3), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), 1, 0)
run("chunks0", mk((4, 3), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), 0, 0)
run("chunks neg", mk((4, 3), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), -1, 0)
run("dim oob", mk((4, 3), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), 2, 2)
run("dim neg oob", mk((4, 3), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), 2, -3)
run("kw", mk((4, 6), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), chunks=2, dim=1)
run("default dim", mk((4, 6), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), 2)
run("bfp8", mk((64, 128), ttnn.bfloat8_b), 2, -1)
run("bfp8 nonal", mk((64, 128), ttnn.bfloat8_b), 3, -1)
run("bfp4", mk((64, 128), ttnn.bfloat4_b), 2, -1)
run("uint32 tile", mk((64, 128), ttnn.uint32, tdt=torch.int32), 2, -1)
run("int32 rm", mk((64, 128), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, tdt=torch.int32), 2, -1)
run("uint16 tile", mk((64, 128), ttnn.uint16, tdt=torch.int32), 2, -1)
run("uint8 rm", mk((64, 128), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, tdt=torch.int32), 2, -1)
run("chunks>n", mk((4, 3), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), 10, 0)
run("zero vol", mk((0, 4), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), 2, 0)
run("zero vol other", mk((4, 0), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), 2, 0)
run("host", ttnn.from_torch(torch.arange(12.0).reshape(4, 3)), 2, 0)
run("host tile", ttnn.from_torch(torch.arange(12.0).reshape(4, 3), layout=ttnn.TILE_LAYOUT), 2, 0)
run("dim float", mk((4, 6), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), 2, 1.0)
run("chunks float", mk((4, 6), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), 2.0, 1)
run("rank0?", mk((4, 6), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT), 2, 0)
x = mk((1, 1, 32, 2560))
try:
    print(ttnn.chunk.__wrapped__ if hasattr(ttnn.chunk, "__wrapped__") else "")
except Exception as e:
    print(e)
ttnn.close_device(dev)
