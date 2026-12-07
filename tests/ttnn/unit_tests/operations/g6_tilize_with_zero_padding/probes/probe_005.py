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
        )
        return o
    except Exception as e:
        print(name, "ERR", type(e).__name__, " | ".join(str(e).splitlines()[:3])[:300])


T = ttnn.tilize_with_zero_padding
for dt in [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint16]:
    x = torch.randint(0, 100, (2, 3, 33, 40)).to(torch.float32)
    t = ttnn.from_torch(x, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    o = run(f"dt={dt}", lambda: T(t))
    if o is not None:
        print("   eq", torch.equal(ttnn.to_torch(o).float(), x))
    for odt in [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.uint32, ttnn.int32, ttnn.uint16]:
        o = run(f"  dt={dt} out={odt}", lambda: T(t, dtype=odt))
        if o is not None:
            r = ttnn.to_torch(o).float()
            print("     maxdiff", (r - x).abs().max().item())
x = torch.randn(1, 1, 40, 64).bfloat16()
t = ttnn.from_torch(x, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
run("pos mc", lambda: T(t, ttnn.L1_MEMORY_CONFIG))
run(
    "out=",
    lambda: T(
        t,
        output_tensor=ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 64, 64]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev),
    ),
)
run(
    "sub_core_grids",
    lambda: T(t, sub_core_grids=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})),
)
for ml, ss, g in [
    (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (32, 64), (1, 0)),
    (ttnn.TensorMemoryLayout.WIDTH_SHARDED, (64, 32), (1, 0)),
    (ttnn.TensorMemoryLayout.BLOCK_SHARDED, (32, 32), (1, 1)),
    (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (20, 64), (1, 0)),
]:
    xs = torch.randn(1, 1, 40 if ss[0] == 20 else 64, 64).bfloat16()
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*g))})
    mc = ttnn.MemoryConfig(ml, ttnn.BufferType.L1, ttnn.ShardSpec(grid, ss, ttnn.ShardOrientation.ROW_MAJOR))
    try:
        ts = ttnn.from_torch(xs, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=mc)
    except Exception as e:
        print("mk sharded ERR", str(e)[:100])
        continue
    o = run(f"sharded {ml} {ss}", lambda: T(ts))
    if o is not None:
        print("   ", o.memory_config(), torch.equal(ttnn.to_torch(o), xs))
    run(f"  sharded {ml} -> DRAM", lambda: T(ts, memory_config=ttnn.DRAM_MEMORY_CONFIG))
    run(
        f"  DRAM -> sharded {ml}",
        lambda: T(ttnn.from_torch(xs, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev), memory_config=mc),
    )
ttnn.close_device(dev)
