import torch, ttnn

dev = ttnn.open_device(device_id=0)


def run(name, fn):
    try:
        o = fn()
        print(
            name,
            "OK",
            tuple(o.shape),
            tuple(o.padded_shape),
            o.dtype,
            o.layout,
            o.memory_config().buffer_type,
            o.memory_config().memory_layout,
            o.storage_type() if hasattr(o, "storage_type") else "",
        )
        return o
    except Exception as e:
        print(name, "ERR", type(e).__name__, str(e).splitlines()[0][:200])


T = ttnn.tilize_with_zero_padding
for dt in [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.uint8, ttnn.bfloat8_b]:
    x = torch.randint(0, 100, (2, 3, 33, 40)).to(torch.float32)
    try:
        t = ttnn.from_torch(x, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    except Exception as e:
        print("from_torch", dt, "ERR", str(e)[:100])
        continue
    run(f"dt={dt}", lambda: T(t))
    for odt in [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.uint32, ttnn.int32]:
        o = run(f"  dt={dt} out={odt}", lambda: T(t, dtype=odt))
for shp in [
    (30,),
    (10, 10),
    (5, 7, 9),
    (2, 2, 3, 4, 5),
    (1, 1, 1, 50304),
    (0, 32),
    (2, 0, 4),
    (64, 64),
    (1,),
    (3, 1, 1),
]:
    x = torch.randn(shp).bfloat16()
    t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    o = run(f"shape={shp}", lambda: T(t))
    if o is not None and o.volume() > 0:
        r = ttnn.to_torch(o)
        print("   eq", torch.equal(r, x), tuple(r.shape))
x = torch.randn(1, 1, 40, 64).bfloat16()
t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
run("mc=L1", lambda: T(t, memory_config=ttnn.L1_MEMORY_CONFIG))
run("pos mc", lambda: T(t, ttnn.L1_MEMORY_CONFIG))
run("use_multicore=False", lambda: T(t, use_multicore=False))
run("kw input_tensor", lambda: T(input_tensor=t))
tl1 = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
run("in L1", lambda: T(tl1))
tt = ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=dev)
o = run("in TILE", lambda: T(tt))
print("   same buffer?", o is not None and o.buffer_address() == tt.buffer_address())
th = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT)
run("host", lambda: T(th))
run(
    "out=",
    lambda: T(
        t,
        output_tensor=ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 64, 64]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev),
    ),
)
run("out kw", lambda: T(t, out=None))
# sharded input
for ml, ss in [
    (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (32, 64)),
    (ttnn.TensorMemoryLayout.WIDTH_SHARDED, (64, 32)),
    (ttnn.TensorMemoryLayout.BLOCK_SHARDED, (32, 32)),
]:
    xs = torch.randn(1, 1, 64, 64).bfloat16()
    if ml == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    elif ml == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
    else:
        grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
    mc = ttnn.MemoryConfig(ml, ttnn.BufferType.L1, ttnn.ShardSpec(grid, ss, ttnn.ShardOrientation.ROW_MAJOR))
    try:
        ts = ttnn.from_torch(xs, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc)
    except Exception as e:
        print("mk sharded ERR", str(e)[:100])
        continue
    o = run(f"sharded {ml}", lambda: T(ts))
    if o is not None:
        print("   ", o.memory_config(), torch.equal(ttnn.to_torch(o), xs))
    run(f"sharded {ml} -> DRAM", lambda: T(ts, memory_config=ttnn.DRAM_MEMORY_CONFIG))
    run(
        f"DRAM -> sharded {ml}",
        lambda: T(ttnn.from_torch(xs, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev), memory_config=mc),
    )
ttnn.close_device(dev)
