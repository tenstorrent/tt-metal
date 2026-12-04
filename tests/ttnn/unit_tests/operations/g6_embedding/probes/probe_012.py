import torch, ttnn, traceback
from ttnn.operations.g6_embedding import g6_embedding

device = ttnn.open_device(device_id=0)


def idx(shape, V, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint32):
    t = torch.randint(0, V, shape)
    tt = t.to(torch.bfloat16) if dtype == ttnn.bfloat16 else t
    return t, ttnn.from_torch(tt, dtype=dtype, layout=layout, device=device)


def w(V, D, layout=ttnn.ROW_MAJOR_LAYOUT):
    t = torch.randn(V, D, dtype=torch.bfloat16)
    return t, ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=layout, device=device)


def shard(ml, x, y, shape):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x - 1, y - 1))])
    return ttnn.MemoryConfig(ml, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shape, ttnn.ShardOrientation.ROW_MAJOR))


def run(name, ishape, V, D, ilayout=ttnn.ROW_MAJOR_LAYOUT, idtype=ttnn.uint32, wlayout=ttnn.ROW_MAJOR_LAYOUT, **kw):
    try:
        ti, i = idx(ishape, V, ilayout, idtype)
        tw, ww = w(V, D, wlayout)
        a = g6_embedding(i, ww, **kw)
        b = ttnn.embedding(i, ww, **kw)
        ta, tb = ttnn.to_torch(a), ttnn.to_torch(b)
        same_spec = (
            tuple(a.shape) == tuple(b.shape),
            tuple(a.padded_shape) == tuple(b.padded_shape),
            a.layout == b.layout,
            a.dtype == b.dtype,
            str(a.memory_config()) == str(b.memory_config()),
        )
        eq = ta.shape == tb.shape and torch.equal(ta.contiguous().view(-1).float(), tb.contiguous().view(-1).float())
        print("CASE", name, "EQ" if eq else "DIFF", same_spec)
    except Exception as e:
        print("CASE", name, "ERR", str(e)[:300].replace("\n", " "))


run("base", (2, 4), 10, 2)
run("tile768", (8, 32), 512, 768, layout=ttnn.TILE_LAYOUT)
run("rm768", (8, 32), 512, 768, layout=ttnn.ROW_MAJOR_LAYOUT)
run("d1_tile", (55, 10), 768, 1, layout=ttnn.TILE_LAYOUT)
run("d1_rm", (55, 10), 768, 1, layout=ttnn.ROW_MAJOR_LAYOUT)
run("bf16_rm", (3, 257), 250, 128, idtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
run("bf16_tileidx", (2, 640), 250, 128, ilayout=ttnn.TILE_LAYOUT, idtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
run("u32_tileidx_rm", (8, 256), 512, 768, ilayout=ttnn.TILE_LAYOUT, layout=ttnn.ROW_MAJOR_LAYOUT)
run("tilew_docs", (2, 4), 10, 4, wlayout=ttnn.TILE_LAYOUT)
run("tilew96", (1, 4096), 512, 96, wlayout=ttnn.TILE_LAYOUT, layout=ttnn.TILE_LAYOUT)
run("rr", (2, 4736), 4096, 1344, layout=ttnn.TILE_LAYOUT, runtime_rows=True)
run(
    "ws",
    (10, 96),
    1000,
    2048,
    layout=ttnn.TILE_LAYOUT,
    memory_config=shard(ttnn.TensorMemoryLayout.WIDTH_SHARDED, 8, 4, (960, 64)),
)
run(
    "bs",
    (10, 96),
    1000,
    2048,
    layout=ttnn.TILE_LAYOUT,
    memory_config=shard(ttnn.TensorMemoryLayout.BLOCK_SHARDED, 4, 6, (160, 512)),
)
run(
    "rm_hs",
    (2, 128),
    200,
    64,
    layout=ttnn.ROW_MAJOR_LAYOUT,
    memory_config=shard(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, 4, 1, (64, 64)),
)
run("bf8", (1, 32), 64, 32, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
run("d8224", (1, 64), 256, 8224, layout=ttnn.TILE_LAYOUT)
ttnn.close_device(device)
