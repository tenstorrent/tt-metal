import torch, ttnn, math

dev = ttnn.open_device(device_id=0)
TILE = 32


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


def rule(i, o, layout):
    if i[-1] != o[-1]:
        return False
    if layout == ttnn.ROW_MAJOR_LAYOUT:
        return True
    ih = i[-2] if len(i) >= 2 else 1
    oh = o[-2] if len(o) >= 2 else 1
    return ih == oh or (ih % 32 == 0 and oh % 32 == 0)


def mc(kind, grid, sh):
    ml = {
        "w": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        "h": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        "b": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    }[kind]
    cr = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid))])
    return ttnn.MemoryConfig(ml, ttnn.BufferType.L1, ttnn.ShardSpec(cr, sh, ttnn.ShardOrientation.ROW_MAJOR))


cases = [
    # (in, out, layout, memcfg)
    ((1, 1, 256, 64), (2, 1, 128, 64), ttnn.TILE_LAYOUT, mc("h", (7, 0), [32, 64])),
    ((1, 1, 256, 64), (256, 64), ttnn.TILE_LAYOUT, mc("h", (7, 0), [32, 64])),
    ((2, 16, 64), (1, 2, 16, 64), ttnn.TILE_LAYOUT, mc("h", (1, 0), [32, 64])),
    ((1, 1, 64, 256), (1, 2, 32, 256), ttnn.TILE_LAYOUT, mc("b", (1, 1), [32, 128])),
    ((1, 1, 64, 256), (64, 256), ttnn.TILE_LAYOUT, mc("b", (1, 1), [32, 128])),
    ((1, 1, 16, 512), (16, 512), ttnn.TILE_LAYOUT, mc("w", (3, 0), [32, 128])),
    ((1, 1, 16, 512), (1, 16, 1, 512), ttnn.TILE_LAYOUT, mc("w", (3, 0), [32, 128])),
    ((1, 1, 16, 512), (1, 1, 32, 256), ttnn.TILE_LAYOUT, mc("w", (3, 0), [32, 128])),
    ((1, 1, 32, 512), (1, 1, 16, 1024), ttnn.TILE_LAYOUT, mc("w", (3, 0), [32, 128])),
    ((1, 1, 64, 64), (1, 1, 32, 128), ttnn.TILE_LAYOUT, mc("h", (1, 0), [32, 64])),
    ((1, 1, 64, 64), (1, 1, 128, 32), ttnn.TILE_LAYOUT, mc("h", (1, 0), [32, 64])),
    ((1, 1, 64, 64), (1, 1, 128, 32), ttnn.ROW_MAJOR_LAYOUT, mc("h", (1, 0), [32, 64])),
    ((1, 1, 64, 64), (1, 4, 16, 64), ttnn.ROW_MAJOR_LAYOUT, mc("h", (1, 0), [32, 64])),
    ((1, 1, 64, 64), (64, 64), ttnn.ROW_MAJOR_LAYOUT, mc("h", (1, 0), [32, 64])),
    ((1, 1, 8, 64), (2, 4, 64), ttnn.TILE_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    ((1, 1, 8, 64), (8, 1, 64), ttnn.TILE_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    ((16, 1, 64), (1, 1, 16, 64), ttnn.TILE_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    ((7, 96), (14, 48), ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    ((7, 96), (1, 672), ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    ((2, 7, 96), (14, 96), ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    ((64, 64), (32, 128), ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG),
    ((1, 1, 2048, 256), (1, 32, 64, 256), ttnn.TILE_LAYOUT, "bf8"),
    ((1, 1, 2048, 256), (1, 32, 64, 256), ttnn.TILE_LAYOUT, "bf8hs"),
]
for i, o, lay, m in cases:
    try:
        dt = ttnn.bfloat16
        if isinstance(m, str):
            dt = ttnn.bfloat8_b
            m = ttnn.DRAM_MEMORY_CONFIG if m == "bf8" else mc("h", (7, 7), [32, 256])
        x = ttnn.from_torch(torch.randn(i), dtype=dt, layout=lay, device=dev, memory_config=m)
        out, p = progs(lambda: ttnn.reshape(x, list(o)))
        r = rule(i, o, lay)
        tag = "F" if (not p) == r else "MISM"
        print(
            tag,
            i,
            o,
            lay,
            m.memory_layout,
            "progs",
            p,
            "rule_view",
            r,
            "same",
            out.buffer_address() == x.buffer_address(),
            "outmc",
            str(out.memory_config())[:230] if out.memory_config() != x.memory_config() else "=in",
            list(out.padded_shape),
        )
    except Exception as e:
        print("ERR", i, o, type(e).__name__, str(e).splitlines()[0][:200])
# memcfg equality semantics
a = mc("w", (7, 0), [512, 640])
print(
    "F eq-flag",
    a,
)
ttnn.close_device(dev)
