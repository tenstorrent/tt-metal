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
        print(name, "ERR", type(e).__name__, " | ".join(str(e).splitlines()[:2])[-200:])


T = ttnn.tilize_with_zero_padding
x = (torch.randn(2, 3, 33, 40) * 50).round()
x[0, 0, 0, :4] = torch.tensor([float("nan"), -0.0, 1e-40, float("inf")])
for dt in [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint16]:
    xx = x.abs().nan_to_num(0, 0, 0) if dt in (ttnn.uint32, ttnn.uint16, ttnn.int32) else x
    t = ttnn.from_torch(xx, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    for odt in [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.uint32, ttnn.int32, ttnn.uint16]:
        o = run(f"  dt={dt} out={odt}", lambda: T(t, output_dtype=odt))
        if o is not None:
            r = ttnn.to_torch(o).float()
            ref = ttnn.to_torch(t).float()
            print(
                "     maxdiff", (r - ref).nan_to_num(123, 123, 123).abs().max().item(), "head", r[0, 0, 0, :4].tolist()
            )
xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
o = run("TILE in out=f32", lambda: T(xt, output_dtype=ttnn.float32))
o = run("TILE in mc L1", lambda: T(xt, memory_config=ttnn.L1_MEMORY_CONFIG))
if o is not None:
    print("  same buf", o.buffer_address() == xt.buffer_address())
o = run("TILE in mc DRAM", lambda: T(xt, memory_config=ttnn.DRAM_MEMORY_CONFIG))
if o is not None:
    print("  same buf", o.buffer_address() == xt.buffer_address())
t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
o = run(
    "Sub grid",
    lambda: T(t, sub_core_grids=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})),
)
o = run(
    "Sub grid mc=False",
    lambda: T(
        t,
        use_multicore=False,
        sub_core_grids=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))}),
    ),
)
for shp in [(0,), (0, 32), (2, 0, 4), (0, 5, 7), (3, 0)]:
    t = ttnn.from_torch(torch.zeros(shp).bfloat16(), layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    o = run(f"Z {shp}", lambda: T(t))
for shp in [(1, 33, 40)]:
    t = ttnn.from_torch(
        torch.zeros(shp),
        dtype=ttnn.float32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    o = run(f"Z L1 f32 {shp}", lambda: T(t, output_dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG))
ttnn.close_device(dev)
