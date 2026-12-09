import torch, ttnn, re

dev = ttnn.open_device(device_id=0)
ML = {
    "w": ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    "h": ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    "b": ttnn.TensorMemoryLayout.BLOCK_SHARDED,
}
ST = {"w": ttnn.ShardStrategy.WIDTH, "h": ttnn.ShardStrategy.HEIGHT, "b": ttnn.ShardStrategy.BLOCK}


def mc(kind, grid, sh):
    cr = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid))])
    return ttnn.MemoryConfig(ML[kind], ttnn.BufferType.L1, ttnn.ShardSpec(cr, sh, ttnn.ShardOrientation.ROW_MAJOR))


cases = [
    ("h", (7, 0), [32, 64], (1, 1, 256, 64), (1, 1, 128, 128)),
    ("h", (7, 0), [32, 64], (1, 1, 256, 64), (1, 1, 512, 32)),
    ("h", (7, 0), [32, 64], (1, 1, 256, 64), (1, 1, 64, 256)),
    ("h", (3, 0), [64, 64], (1, 1, 256, 64), (1, 8, 16, 128)),
    ("h", (1, 0), [32, 64], (1, 1, 64, 64), (1, 1, 32, 128)),
    ("h", (3, 1), [32, 64], (1, 1, 256, 64), (1, 1, 128, 128)),
    ("w", (7, 0), [32, 640], (1, 1, 16, 5120), (1, 1, 32, 2560)),
    ("w", (7, 0), [32, 640], (1, 1, 16, 5120), (1, 1, 64, 1280)),
    ("w", (7, 0), [32, 640], (1, 16, 5120), (16, 1, 5120)),
    ("w", (3, 0), [32, 96], (1, 1, 32, 384), (1, 1, 64, 192)),
    ("b", (1, 1), [32, 128], (1, 1, 64, 256), (1, 1, 128, 128)),
    ("b", (1, 1), [32, 128], (1, 1, 64, 256), (1, 1, 32, 512)),
    ("b", (3, 1), [64, 64], (1, 1, 128, 256), (1, 1, 256, 128)),
    ("b", (1, 3), [32, 128], (1, 1, 128, 256), (1, 1, 256, 128)),
]
for k, g, sh, i, o in cases:
    x = ttnn.from_torch(
        torch.randn(i), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc(k, g, sh)
    )
    out = ttnn.reshape(x, list(o))
    want = out.memory_config()
    cr = ttnn.CoreGrid(y=g[1] + 1, x=g[0] + 1)
    try:
        cand = ttnn.create_sharded_memory_config(list(out.padded_shape), cr, ST[k], ttnn.ShardOrientation.ROW_MAJOR)
        print(
            "S",
            k,
            i,
            "->",
            o,
            "helper==native:",
            cand == want,
            "| helper",
            re.search(r"shape=\[\d+, \d+\]", str(cand)).group(0),
            "| native",
            re.search(r"shape=\[\d+, \d+\]", str(want)).group(0),
            str(want)[30:45],
        )
    except Exception as e:
        print("ERR", k, i, o, type(e).__name__, str(e).splitlines()[0][:200])
ttnn.close_device(dev)
