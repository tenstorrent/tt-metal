import torch, ttnn

dev = ttnn.open_device(device_id=0)
L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG


def info(t):
    mc = t.memory_config()
    return f"shape={list(t.shape)} pad={list(t.padded_shape)} dt={t.dtype} lay={t.layout} mc={mc}"


def E(name, f):
    try:
        print("OK", name, f(), flush=True)
    except Exception as e:
        print("ERR", name, type(e).__name__, str(e).splitlines()[0][:200], flush=True)


xt = ttnn.from_torch(torch.randn(64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
xh = ttnn.from_torch(torch.randn(64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
# E("host", lambda: [info(t) + str(t.storage_type()) for t in ttnn.split(xh, 32, -1)])
E("allkw", lambda: len(ttnn.split(input_tensor=xt, split_size=32, dim=-1)))
E("mcpos", lambda: len(ttnn.split(xt, 32, -1, DRAM)))
E("split_sizes kw", lambda: len(ttnn.split(xt, split_sizes=[32, 32], dim=-1)))
for kwn in ["output_tensor", "optional_tensor", "out", "output_tensors", "optional_output_tensors", "queue_id"]:
    pre = [
        ttnn.from_torch(torch.zeros(64, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) for _ in range(2)
    ]
    E(
        "kw " + kwn,
        lambda: [o.buffer_address() == p.buffer_address() for o, p in zip(ttnn.split(xt, 32, -1, **{kwn: pre}), pre)],
    )
E("kw None mc", lambda: len(ttnn.split(xt, 32, -1, memory_config=None)))
E("dim None", lambda: len(ttnn.split(xt, 32, None)))
E("no dim", lambda: [info(t) for t in ttnn.split(xt, 32)][:1])
# E("bool ss", lambda: len(ttnn.split(xt, True, -1)))
E("np int", lambda: __import__("numpy").int64(32) and len(ttnn.split(xt, __import__("numpy").int64(32), -1)))
E("list of 1", lambda: [info(t) for t in ttnn.split(xt, [64], -1)])
E("int ss eq N view?", lambda: [(t.buffer_address() == xt.buffer_address()) for t in ttnn.split(xt, 64, -1)])
E("int ss > N view?", lambda: [(t.buffer_address() == xt.buffer_address()) for t in ttnn.split(xt, 100, -1)])
# bfp8 non-aligned dtype quirk
for shp, ss in [([64, 64], 16), ([64, 64], 48), ([64, 96], 40), ([64, 64], [16, 48]), ([48, 64], 16)]:
    x8 = ttnn.from_torch(torch.randn(shp), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    E(f"bfp8 {shp} {ss} d-1", lambda: [str(t.dtype)[9:] for t in ttnn.split(x8, ss, -1)])
    E(
        f"bfp8 {shp} {ss} d0",
        lambda: [str(t.dtype)[9:] for t in ttnn.split(x8, ss, 0)] if not isinstance(ss, list) else None,
    )
xr = ttnn.from_torch(torch.randn(64, 64), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
E(
    "rm bfp8?",
    lambda: ttnn.from_torch(torch.randn(64, 64), dtype=ttnn.bfloat8_b, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev),
)
for dt in [ttnn.float32, ttnn.int32, ttnn.uint16, ttnn.uint8, ttnn.uint32]:
    xx = ttnn.from_torch(
        torch.randint(0, 50, (64, 64)).to(torch.float32 if dt == ttnn.float32 else torch.int32),
        dtype=dt,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
    )
    E(
        f"{dt} nonalign tile",
        lambda: [str(t.dtype)[9:] + str(list(t.padded_shape)) for t in ttnn.split(xx, 20, -1)]
        + [
            torch.equal(ttnn.to_torch(a).to(torch.float32), b.float())
            for a, b in zip(ttnn.split(xx, 20, -1), torch.split(ttnn.to_torch(xx).float(), 20, -1))
        ],
    )
ttnn.close_device(dev)
