import torch, ttnn

dev = ttnn.open_device(device_id=0)


def sd(t):
    mc = t.memory_config()
    ss = mc.shard_spec
    s = f"{mc.memory_layout} {mc.buffer_type}"
    if ss is not None:
        s += f" grid={ss.grid} shape={ss.shape} or={ss.orientation}"
    return f"shape={list(t.shape)} pad={list(t.padded_shape)} {t.dtype} {t.layout} pages={t.buffer_num_pages() if t.is_allocated() else None} psize={t.buffer_page_size() if t.is_allocated() else None} {s}"


def run(name, *a, **k):
    try:
        out = ttnn.chunk(*a, **k)
        print("OK", name, "n=", len(out), "in:", sd(a[0]))
        for o in out:
            print("   ", sd(o))
        return out
    except Exception as e:
        print("ERR", name, type(e).__name__, str(e).splitlines()[0][:300] if str(e) else "")


def mk(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mc=ttnn.DRAM_MEMORY_CONFIG, tdt=torch.float32):
    n = 1
    for s in shape:
        n *= s
    t = torch.arange(n, dtype=tdt).reshape(shape)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=dev, memory_config=mc)


def cfg(shard, grid, strat, orient=ttnn.ShardOrientation.ROW_MAJOR):
    return ttnn.create_sharded_memory_config(shard, grid, strat, orient, use_height_and_width_as_shard_shape=True)


H, W, B = ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH, ttnn.ShardStrategy.BLOCK
run("hs 3c H c2", mk((192, 64), mc=cfg((64, 64), ttnn.CoreGrid(y=1, x=3), H)), 2, -2)
run("hs 3c H c3", mk((192, 64), mc=cfg((64, 64), ttnn.CoreGrid(y=1, x=3), H)), 3, -2)
run("hs 3c H c4", mk((192, 64), mc=cfg((64, 64), ttnn.CoreGrid(y=1, x=3), H)), 4, -2)
run("hs 3c W c3", mk((192, 96), mc=cfg((64, 96), ttnn.CoreGrid(y=1, x=3), H)), 3, -1)
run("hs 3c W c2 nonal", mk((192, 96), mc=cfg((64, 96), ttnn.CoreGrid(y=1, x=3), H)), 2, -1)
run("hs 3d batch", mk((3, 64, 64), mc=cfg((64, 64), ttnn.CoreGrid(y=1, x=3), H)), 3, 0)
run("hs 3d batch c2", mk((3, 64, 64), mc=cfg((64, 64), ttnn.CoreGrid(y=1, x=3), H)), 2, 0)
run("ws W c3", mk((64, 192), mc=cfg((64, 64), ttnn.CoreGrid(y=1, x=3), W)), 3, -1)
run("ws W c2", mk((64, 192), mc=cfg((64, 64), ttnn.CoreGrid(y=1, x=3), W)), 2, -1)
run("hs uneven", mk((160, 64), mc=cfg((64, 64), ttnn.CoreGrid(y=1, x=3), H)), 2, -2)
run("hs rm W c2", mk((8, 64), layout=ttnn.ROW_MAJOR_LAYOUT, mc=cfg((3, 64), ttnn.CoreGrid(y=1, x=3), H)), 2, -1)
run("hs rm H c3", mk((9, 64), layout=ttnn.ROW_MAJOR_LAYOUT, mc=cfg((3, 64), ttnn.CoreGrid(y=1, x=3), H)), 3, 0)
run("hs rm H c2", mk((9, 64), layout=ttnn.ROW_MAJOR_LAYOUT, mc=cfg((3, 64), ttnn.CoreGrid(y=1, x=3), H)), 2, 0)
run("ws rm W", mk((8, 96), layout=ttnn.ROW_MAJOR_LAYOUT, mc=cfg((8, 32), ttnn.CoreGrid(y=1, x=3), W)), 3, -1)
run("ws rm H", mk((8, 96), layout=ttnn.ROW_MAJOR_LAYOUT, mc=cfg((8, 32), ttnn.CoreGrid(y=1, x=3), W)), 2, 0)
run(
    "hs col orient", mk((192, 64), mc=cfg((64, 64), ttnn.CoreGrid(y=3, x=1), H, ttnn.ShardOrientation.COL_MAJOR)), 2, -1
)
run(
    "dram sharded",
    mk(
        (64, 192),
        mc=ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(
                ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(2, 0))]),
                (64, 64),
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        ),
    ),
    3,
    -1,
)
ttnn.close_device(dev)
