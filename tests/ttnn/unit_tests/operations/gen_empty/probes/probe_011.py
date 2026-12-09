import itertools, torch, ttnn
from ttnn.operations.gen_empty import gen_empty

dev = ttnn.open_device(device_id=0)
print("PROBE devtype", type(dev).__mro__)
print("PROBE has Device", hasattr(ttnn, "Device"), getattr(ttnn, "Device", None))


def styles(shape, dt, lay, mc):
    D = dev
    return {
        "kw_spec": ((shape,), dict(dtype=dt, layout=lay, device=D, memory_config=mc)),
        "kw_other": ((shape,), dict(device=D, memory_config=mc, layout=lay, dtype=dt)),
        "kw_shape": ((), dict(shape=shape, dtype=dt, layout=lay, device=D, memory_config=mc)),
        "pos5": ((shape, dt, lay, D, mc), {}),
        "pos4_mc": ((shape, dt, lay, D), dict(memory_config=mc)),
        "pos2_kw": ((shape, dt), dict(layout=lay, device=D, memory_config=mc)),
        "dev_only": ((shape,), dict(device=D)),
    }


def out(fn, a, k):
    try:
        t = fn(*a, **k)
        r = ("ok", t.spec, repr(t.tensor_topology()) if hasattr(t, "tensor_topology") else None)
        ttnn.deallocate(t)
        return r
    except Exception as e:
        return ("err", type(e).__name__, str(e).splitlines()[0][:90])


bad = 0
n = 0
shapes = [
    [50],
    [3, 50],
    [2, 3, 50],
    [1, 2, 3, 50],
    [1, 1, 2, 3, 50],
    [1, 1, 1, 2, 3, 50],
    [0],
    [4, 0, 32],
    [1, 0, 1, 64],
]
mcs = {"dram": ttnn.DRAM_MEMORY_CONFIG, "l1": ttnn.L1_MEMORY_CONFIG}
for s, ty, dt, lay, mcn in itertools.product(
    shapes,
    ["tuple", "list", "Shape", "Size"],
    [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b],
    [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT],
    mcs,
):
    shape = {"tuple": tuple(s), "list": list(s), "Shape": ttnn.Shape(s), "Size": torch.Size(s)}[ty]
    for st, (a, k) in styles(shape, dt, lay, mcs[mcn]).items():
        n += 1
        so = out(ttnn.empty, a, k)
        go = out(gen_empty, a, k)
        same = so[0] == go[0] and (so[1:] == go[1:] if so[0] == "ok" else so[1] == go[1])
        if not same:
            bad += 1
            if bad < 40:
                print("PROBE MISMATCH", s, ty, dt, lay, mcn, st, "| stock", so, "| gen", go)
print("PROBE total", n, "mismatch", bad)
ttnn.close_device(dev)
