import torch, ttnn, importlib

m = importlib.import_module("ttnn.operations.g6_slice.g6_slice")
dev = ttnn.open_device(device_id=0)


def run(name, x, layout, dtype, starts, ends, steps=None, mc=None, **kw):
    t = ttnn.from_torch(x, dtype=dtype, layout=layout, device=dev, memory_config=mc or ttnn.DRAM_MEMORY_CONFIG)
    try:
        o = m.g6_slice(t, starts, ends, steps, **kw)
        ref = x[tuple(slice(b, e, s) for b, e, s in zip(starts, ends, steps or [1] * len(starts)))]
        got = ttnn.to_torch(o)
        ok = got.shape == ref.shape and torch.equal(got.to(ref.dtype), ref)
        print(name, "OK" if ok else f"MISMATCH {got.shape} {ref.shape}", o.memory_config().memory_layout)
        if not ok and got.shape == ref.shape:
            d = (got.to(ref.dtype) != ref).nonzero()
            print("  first diffs", d[:5].tolist(), got.flatten()[:8], ref.flatten()[:8])
    except Exception as e:
        print(name, "ERR", type(e).__name__, str(e)[:300])


x = torch.randn(1, 2, 64, 96).to(torch.bfloat16)
run("rm_strided", x, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, [0, 0, 1, 3], [1, 2, 64, 90], [1, 1, 2, 3])
run("tile_strided", x, ttnn.TILE_LAYOUT, ttnn.bfloat16, [0, 0, 1, 3], [1, 2, 64, 90], [1, 1, 2, 3])
run(
    "tile_unit_l1out",
    x,
    ttnn.TILE_LAYOUT,
    ttnn.bfloat16,
    [0, 0, 0, 0],
    [1, 2, 32, 64],
    mc=None,
    memory_config=ttnn.L1_MEMORY_CONFIG,
)
x5 = torch.randn(2, 3, 4, 40, 50).to(torch.bfloat16)
run("rank5_tile", x5, ttnn.TILE_LAYOUT, ttnn.bfloat16, [1, 0, 1, 3, 5], [2, 3, 4, 33, 45])
run("rank5_rm", x5, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, [1, 0, 1, 3, 5], [2, 3, 4, 33, 45], [1, 2, 1, 3, 2])
xi = torch.randint(0, 60000, (1, 1, 64, 64), dtype=torch.int32)
run("uint16_tile", xi, ttnn.TILE_LAYOUT, ttnn.uint16, [0, 0, 2, 1], [1, 1, 60, 63], [1, 1, 3, 2])
run("uint16_rm", xi, ttnn.ROW_MAJOR_LAYOUT, ttnn.uint16, [0, 0, 2, 1], [1, 1, 60, 63], [1, 1, 3, 2])
xu = torch.randint(0, 255, (1, 1, 16, 40), dtype=torch.int32)
run("uint8_rm", xu.to(torch.uint8), ttnn.ROW_MAJOR_LAYOUT, ttnn.uint8, [0, 0, 2, 1], [1, 1, 16, 39], [1, 1, 3, 2])
x1 = torch.randn(100).to(torch.bfloat16)
run("rank1_rm", x1, ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, [3], [77], [2])
run("rank1_tile", x1, ttnn.TILE_LAYOUT, ttnn.bfloat16, [3], [77])
grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
in_cfg = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(grid, (10, 16), ttnn.ShardOrientation.ROW_MAJOR),
)
out_cfg = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(grid, (8, 16), ttnn.ShardOrientation.ROW_MAJOR),
)
xh = torch.randn(1, 1, 40, 16).to(torch.bfloat16)
run(
    "rm_height_sharded",
    xh,
    ttnn.ROW_MAJOR_LAYOUT,
    ttnn.bfloat16,
    [0, 0, 0, 0],
    [1, 1, 32, 16],
    mc=in_cfg,
    memory_config=out_cfg,
)
ttnn.close_device(dev)
