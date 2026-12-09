import torch, ttnn

dev = ttnn.open_device(device_id=0)


def progs(fn):
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    try:
        out = fn()
    finally:
        g = ttnn.graph.end_graph_capture()
    return out, [
        n["params"].get("name", "?")
        for n in g
        if n.get("node_type") == "function_start" and "program_factory_type" in n.get("params", {})
    ]


def mk(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mc=ttnn.DRAM_MEMORY_CONFIG):
    t = torch.randn(shape) if dtype not in (ttnn.int32,) else torch.randint(0, 100, shape, dtype=torch.int32)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=dev, memory_config=mc)


def ws(shape, grid, sh, kind="width"):
    ml = {
        "width": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        "height": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        "block": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    }[kind]
    cr = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid))])
    return ttnn.MemoryConfig(ml, ttnn.BufferType.L1, ttnn.ShardSpec(cr, sh, ttnn.ShardOrientation.ROW_MAJOR))


cases = [
    ("bf8 view", lambda: mk((1, 1, 2048, 256), ttnn.bfloat8_b), (1, 32, 64, 256), None),
    ("bf8 copy facerow", lambda: mk((1, 16, 6, 256), ttnn.bfloat8_b), (1, 1, 16, 1536), None),
    ("bf8 copy 16x64", lambda: mk((16, 1, 64), ttnn.bfloat8_b), (1, 1, 16, 64), None),
    ("bf8 copy elemrun", lambda: mk((1, 185), ttnn.bfloat8_b), (1, 1, 185, 1), None),
    ("bf8 copy lastdim", lambda: mk((1, 1, 64, 128), ttnn.bfloat8_b), (1, 1, 128, 64), None),
    ("L1 view", lambda: mk((1, 1, 2048), mc=ttnn.L1_MEMORY_CONFIG), (1, 1, 1, 2048), None),
    ("L1 identity", lambda: mk((1, 1, 16, 2048), mc=ttnn.L1_MEMORY_CONFIG), (1, 1, 16, 2048), None),
    ("L1 copy", lambda: mk((1, 16, 6, 256), mc=ttnn.L1_MEMORY_CONFIG), (1, 1, 16, 1536), None),
    ("L1 RM copy", lambda: mk((1, 4096), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG), (4096, 1), None),
    ("L1 3arg", lambda: mk((1, 1, 32, 64), mc=ttnn.L1_MEMORY_CONFIG), (1, 1, 1, 64), (1, 1, 32, 64)),
    ("WS identity", lambda: mk((1, 1, 16, 5120), mc=ws((1, 1, 16, 5120), (7, 0), [32, 640])), (1, 1, 16, 5120), None),
    ("WS 4->3", lambda: mk((1, 1, 1, 5120), mc=ws(None, (9, 3), [32, 128])), (1, 1, 5120), None),
    ("WS 3->4", lambda: mk((1, 1, 5120), mc=ws(None, (9, 3), [32, 128])), (1, 1, 1, 5120), None),
    ("WS copy H", lambda: mk((1, 1, 16, 5120), mc=ws(None, (7, 0), [32, 640])), (1, 1, 32, 2560), None),
    ("WS copy 16->1x16", lambda: mk((1, 16, 5120), mc=ws(None, (7, 0), [32, 640])), (16, 1, 5120), None),
    ("HS copy", lambda: mk((1, 1, 256, 64), mc=ws(None, (7, 0), [32, 64], "height")), (1, 1, 128, 128), None),
    ("HS view", lambda: mk((1, 1, 256, 64), mc=ws(None, (7, 0), [32, 64], "height")), (1, 4, 64, 64), None),
    ("BS copy", lambda: mk((1, 1, 64, 256), mc=ws(None, (1, 1), [32, 128], "block")), (1, 1, 128, 128), None),
    ("3arg dram", lambda: mk((16, 32, 1536)), (16, 1, 1536), (16, 32, 1536)),
    ("3arg dram up", lambda: mk((16, 1, 1536)), (16, 32, 1536), (16, 32, 1536)),
    ("3arg dram 3844", lambda: mk((1, 3872, 1536)), (1, 3844, 1536), (1, 3872, 1536)),
    ("3arg same", lambda: mk((1, 128, 1536)), (1, 128, 1536), (1, 128, 1536)),
    ("3arg copy?", lambda: mk((1, 64, 128)), (1, 128, 64), (1, 128, 64)),
]
for name, mkx, shp, pad in cases:
    try:
        x = mkx()
        f = (
            (lambda: ttnn.reshape(x, ttnn.Shape(list(shp)), ttnn.Shape(list(pad))))
            if pad
            else (lambda: ttnn.reshape(x, list(shp)))
        )
        out, p = progs(f)
        print(
            "FORM",
            name,
            "| in",
            list(x.shape),
            list(x.padded_shape),
            x.dtype,
            "| out",
            list(out.shape),
            list(out.padded_shape),
            out.dtype,
            out.layout,
            "| progs",
            p,
            "| sameaddr",
            out.buffer_address() == x.buffer_address(),
            "| outmc",
            out.memory_config(),
            "| inmc_eq",
            out.memory_config() == x.memory_config(),
        )
    except Exception as e:
        print("ERR", name, type(e).__name__, str(e).splitlines()[0][:300])
ttnn.close_device(dev)
