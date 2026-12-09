import torch, ttnn, re

dev = ttnn.open_device(device_id=0)


def mc(kind, grid, sh):
    ml = {
        "w": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        "h": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        "b": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    }[kind]
    cr = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid))])
    return ttnn.MemoryConfig(ml, ttnn.BufferType.L1, ttnn.ShardSpec(cr, sh, ttnn.ShardOrientation.ROW_MAJOR))


def short(m):
    s = str(m)
    lay = re.search(r"TensorMemoryLayout::(\w+)", s).group(1)[:1]
    ss = re.search(r"shard_spec=ShardSpec\{grid=(\[.*?\]), shape=\[(\d+), (\d+)\]", s)
    nd = re.search(r"created_with_nd_shard_spec=(\d)", s).group(1)
    g = re.findall(r'"x":(\d+),"y":(\d+)', ss.group(1)) if ss else None
    return f"{lay} grid={g} shard=[{ss.group(2)},{ss.group(3)}] nd={nd}" if ss else s[:80]


cases = [
    ("h", (7, 0), [32, 64], (1, 1, 256, 64), (1, 1, 128, 128)),
    ("h", (7, 0), [32, 64], (1, 1, 256, 64), (1, 1, 512, 32)),
    ("h", (7, 0), [32, 64], (1, 1, 256, 64), (1, 1, 64, 256)),
    ("h", (7, 0), [64, 64], (1, 1, 512, 64), (1, 1, 256, 128)),
    ("h", (3, 0), [64, 64], (1, 1, 256, 64), (1, 1, 128, 128)),
    ("h", (3, 0), [64, 64], (1, 1, 256, 64), (2, 1, 64, 128)),
    ("h", (3, 0), [64, 64], (1, 1, 256, 64), (1, 8, 16, 128)),
    ("h", (3, 0), [64, 96], (1, 1, 256, 96), (1, 1, 128, 192)),
    ("h", (1, 0), [32, 64], (1, 1, 64, 64), (1, 1, 32, 128)),
    ("h", (3, 1), [32, 64], (1, 1, 256, 64), (1, 1, 128, 128)),
    ("w", (7, 0), [32, 640], (1, 1, 16, 5120), (1, 1, 32, 2560)),
    ("w", (7, 0), [32, 640], (1, 1, 16, 5120), (1, 1, 8, 10240)),
    ("w", (7, 0), [32, 640], (1, 1, 16, 5120), (1, 1, 64, 1280)),
    ("w", (7, 0), [32, 640], (1, 16, 5120), (16, 1, 5120)),
    ("w", (3, 0), [32, 128], (1, 1, 32, 512), (1, 1, 16, 1024)),
    ("w", (3, 0), [32, 128], (1, 1, 32, 512), (1, 1, 64, 256)),
    ("w", (3, 0), [64, 128], (1, 1, 64, 512), (1, 1, 128, 256)),
    ("w", (3, 0), [32, 96], (1, 1, 32, 384), (1, 1, 64, 192)),
    ("b", (1, 1), [32, 128], (1, 1, 64, 256), (1, 1, 128, 128)),
    ("b", (1, 1), [32, 128], (1, 1, 64, 256), (1, 1, 32, 512)),
    ("b", (3, 1), [64, 64], (1, 1, 128, 256), (1, 1, 256, 128)),
    ("b", (3, 1), [64, 64], (1, 1, 128, 256), (1, 1, 64, 512)),
    ("b", (1, 3), [32, 128], (1, 1, 128, 256), (1, 1, 256, 128)),
]
for k, g, sh, i, o in cases:
    try:
        x = ttnn.from_torch(
            torch.randn(i), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc(k, g, sh)
        )
        out = ttnn.reshape(x, list(o))
        print(
            "S", k, "grid", g, "in", i, sh, "->", o, "padded", list(out.padded_shape), "|", short(out.memory_config())
        )
    except Exception as e:
        print("ERR", k, i, o, type(e).__name__, str(e).splitlines()[0][:150])
ttnn.close_device(dev)
