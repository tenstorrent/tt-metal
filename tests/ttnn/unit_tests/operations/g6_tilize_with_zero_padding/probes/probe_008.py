import torch, ttnn
from ttnn.operations.g6_tilize_with_zero_padding import g6_tilize_with_zero_padding as G

dev = ttnn.open_device(device_id=0)


def bits(t):
    t = t.contiguous()
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


def cmp(name, t, **kw):
    try:
        s = ttnn.tilize_with_zero_padding(t, **kw)
    except Exception as e:
        s = e
    try:
        g = G(t, **kw)
    except Exception as e:
        g = e
    if isinstance(s, Exception) or isinstance(g, Exception):
        print(
            "ERR"
            if type(s) != type(g) and not (isinstance(s, RuntimeError) and isinstance(g, RuntimeError))
            else "OK ",
            name,
            "stock:",
            type(s).__name__,
            "ours:",
            type(g).__name__,
            str(g)[:150] if isinstance(g, Exception) else "",
        )
        return
    meta_s = (tuple(s.shape), tuple(s.padded_shape), s.dtype, s.layout, s.memory_config())
    meta_g = (tuple(g.shape), tuple(g.padded_shape), g.dtype, g.layout, g.memory_config())
    vs = s.cpu().to_torch_with_padded_shape()
    vg = g.cpu().to_torch_with_padded_shape()
    same = vs.shape == vg.shape and torch.equal(bits(vs), bits(vg))
    print(
        "OK " if (same and meta_s == meta_g) else "BAD",
        name,
        "" if meta_s == meta_g else f"meta {meta_s[:3]} vs {meta_g[:3]}",
        ""
        if same
        else f"values differ {(vs.float()-vg.float()).abs().max() if vs.shape==vg.shape else (vs.shape, vg.shape)}",
    )


torch.manual_seed(0)


def mk(shape, dt, mc=ttnn.DRAM_MEMORY_CONFIG):
    if dt in (ttnn.int32, ttnn.uint32, ttnn.uint16):
        x = torch.randint(0, 30000, shape).to(torch.int32)
    else:
        x = torch.randn(shape) * 100
    return ttnn.from_torch(x, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc)


for dt in [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint16]:
    for shp in [
        (30,),
        (10, 10),
        (5, 7, 9),
        (2, 3, 33, 40),
        (1, 1, 64, 64),
        (2, 2, 3, 4, 5),
        (1, 1, 1, 50304),
        (17, 32, 1094),
        (1, 1, 100, 7104),
    ]:
        cmp(f"{dt} {shp}", mk(shp, dt), use_multicore=True)
for dt in [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint16]:
    t = mk((2, 3, 33, 40), dt)
    for odt in [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.uint32, ttnn.int32, ttnn.uint16]:
        cmp(f"{dt}->{odt}", t, output_dtype=odt)
t = mk((1, 1, 40, 64), ttnn.bfloat16)
cmp("mc L1", t, memory_config=ttnn.L1_MEMORY_CONFIG)
cmp("in L1", mk((1, 1, 40, 70), ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG))
cmp("in L1 -> DRAM", mk((1, 1, 40, 70), ttnn.float32, ttnn.L1_MEMORY_CONFIG), memory_config=ttnn.DRAM_MEMORY_CONFIG)
cmp(
    "subgrid",
    mk((3, 1, 315, 384), ttnn.bfloat16),
    sub_core_grids=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(2, 3))}),
)
cmp("single", mk((3, 1, 315, 384), ttnn.bfloat16), use_multicore=False)
tt = ttnn.from_torch(torch.randn(1, 1, 40, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
cmp("tile in", tt)
for shp in [(0,), (0, 32), (2, 0, 4), (0, 5, 7), (3, 0)]:
    cmp(
        f"zero {shp}",
        ttnn.from_torch(torch.zeros(shp).bfloat16(), layout=ttnn.ROW_MAJOR_LAYOUT, device=dev),
        use_multicore=True,
    )
cmp(
    "uint8",
    ttnn.from_torch(torch.zeros(4, 40).to(torch.uint8), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev),
)
ttnn.close_device(dev)
