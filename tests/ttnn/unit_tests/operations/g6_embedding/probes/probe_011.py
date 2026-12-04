import torch, ttnn

device = ttnn.open_device(device_id=0)
g = device.compute_with_storage_grid_size()
print("GRID", g.x, g.y)


def desc(name, out):
    print(
        "CASE",
        name,
        "shape",
        tuple(out.shape),
        "padded",
        tuple(out.padded_shape),
        out.layout,
        out.dtype,
        out.memory_config(),
    )


def idx(shape, V, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint32):
    t = torch.randint(0, V, shape)
    if dtype == ttnn.bfloat16:
        t = t.to(torch.bfloat16)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device)


def w(V, D, layout=ttnn.ROW_MAJOR_LAYOUT):
    return ttnn.from_torch(torch.randn(V, D, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=layout, device=device)


def shard(ml, x, y, shape):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x - 1, y - 1))])
    return ttnn.MemoryConfig(ml, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shape, ttnn.ShardOrientation.ROW_MAJOR))


def run(name, f):
    try:
        desc(name, f())
    except Exception as e:
        print("CASE", name, "ERR", str(e).splitlines()[0][:200])


run("base", lambda: ttnn.embedding(idx((2, 4), 10), w(10, 2)))
run("docs_tilew", lambda: ttnn.embedding(idx((2, 4), 10), w(10, 4, ttnn.TILE_LAYOUT)))
run("tilew_tileout", lambda: ttnn.embedding(idx((1, 64), 64), w(64, 96, ttnn.TILE_LAYOUT), layout=ttnn.TILE_LAYOUT))
run("rm768", lambda: ttnn.embedding(idx((8, 32), 512), w(512, 768), layout=ttnn.ROW_MAJOR_LAYOUT))
run("tile768", lambda: ttnn.embedding(idx((8, 32), 512), w(512, 768), layout=ttnn.TILE_LAYOUT))
run("d1_tile", lambda: ttnn.embedding(idx((55, 10), 768), w(768, 1), layout=ttnn.TILE_LAYOUT))
run("d1_rm", lambda: ttnn.embedding(idx((55, 10), 768), w(768, 1), layout=ttnn.ROW_MAJOR_LAYOUT))
run("s1_tile", lambda: ttnn.embedding(idx((55, 1), 768), w(768, 128), layout=ttnn.TILE_LAYOUT))
run(
    "tileidx_rm",
    lambda: ttnn.embedding(idx((8, 256), 512, ttnn.TILE_LAYOUT), w(512, 768), layout=ttnn.ROW_MAJOR_LAYOUT),
)
run(
    "bf16idx_rm",
    lambda: ttnn.embedding(idx((3, 257), 250, dtype=ttnn.bfloat16), w(250, 128), layout=ttnn.ROW_MAJOR_LAYOUT),
)
run(
    "bf16idx_tile_tileout",
    lambda: ttnn.embedding(
        idx((1, 32), 250, ttnn.TILE_LAYOUT, ttnn.bfloat16), w(250, 64), layout=ttnn.ROW_MAJOR_LAYOUT
    ),
)
run("rank1", lambda: ttnn.embedding(idx((40,), 250), w(250, 64), layout=ttnn.TILE_LAYOUT))
run("rank1_rm", lambda: ttnn.embedding(idx((40,), 250), w(250, 64)))
run("rank3idx", lambda: ttnn.embedding(idx((2, 3, 40), 250), w(250, 64), layout=ttnn.TILE_LAYOUT))
run(
    "rank3w",
    lambda: ttnn.embedding(
        idx((2, 40), 250),
        ttnn.from_torch(torch.randn(1, 250, 64, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device),
        layout=ttnn.TILE_LAYOUT,
    ),
)
run(
    "ws",
    lambda: ttnn.embedding(
        idx((10, 96), 1000),
        w(1000, 2048),
        layout=ttnn.TILE_LAYOUT,
        memory_config=shard(ttnn.TensorMemoryLayout.WIDTH_SHARDED, 8, 4, (960, 64)),
    ),
)
run(
    "hs",
    lambda: ttnn.embedding(
        idx((10, 96), 1000),
        w(1000, 2048),
        layout=ttnn.TILE_LAYOUT,
        memory_config=shard(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, 6, 1, (160, 2048)),
    ),
)
run(
    "bs",
    lambda: ttnn.embedding(
        idx((10, 96), 1000),
        w(1000, 2048),
        layout=ttnn.TILE_LAYOUT,
        memory_config=shard(ttnn.TensorMemoryLayout.BLOCK_SHARDED, 4, 6, (160, 512)),
    ),
)
run(
    "rm_hs",
    lambda: ttnn.embedding(
        idx((2, 128), 200),
        w(200, 64),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=shard(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, 4, 1, (64, 64)),
    ),
)
run(
    "l1int_tile",
    lambda: ttnn.embedding(
        idx((2, 128), 200), w(200, 64), layout=ttnn.TILE_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG
    ),
)
run(
    "idx_l1",
    lambda: ttnn.embedding(
        ttnn.from_torch(
            torch.randint(0, 200, (2, 128)), dtype=ttnn.uint32, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
        ),
        w(200, 64),
        layout=ttnn.TILE_LAYOUT,
    ),
)
run("bf8", lambda: ttnn.embedding(idx((1, 32), 64), w(64, 32), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b))
run("bf8_rm", lambda: ttnn.embedding(idx((1, 32), 64), w(64, 32), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat8_b))
run("f32", lambda: ttnn.embedding(idx((1, 32), 64), w(64, 32), layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32))
run("rr", lambda: ttnn.embedding(idx((2, 256), 512), w(512, 128), layout=ttnn.TILE_LAYOUT, runtime_rows=True))
pre = ttnn.allocate_tensor_on_device(
    ttnn.Shape([2, 1, 256, 1024]),
    ttnn.bfloat16,
    ttnn.TILE_LAYOUT,
    device,
    shard(ttnn.TensorMemoryLayout.WIDTH_SHARDED, 8, 1, (512, 128)),
)
run(
    "prealloc_ws",
    lambda: ttnn.embedding(idx((2, 256), 4096), w(4096, 1024), layout=ttnn.TILE_LAYOUT, output_tensor=pre),
)
pre2 = ttnn.allocate_tensor_on_device(
    ttnn.Shape([256, 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
)
run(
    "prealloc_r2",
    lambda: ttnn.embedding(
        idx((256,), 512), w(512, 128), layout=ttnn.TILE_LAYOUT, output_tensor=pre2, runtime_rows=True
    ),
)
run(
    "binary1row",
    lambda: ttnn.embedding(
        idx((1, 256), 1), w(1, 128), layout=ttnn.TILE_LAYOUT, embeddings_type=ttnn.EmbeddingsType.BINARY
    ),
)
run("padded", lambda: ttnn.embedding(idx((1, 32), 32), w(32, 64), layout=ttnn.TILE_LAYOUT, padding_idx=1))
run(
    "w4d",
    lambda: ttnn.embedding(
        idx((1, 32), 32), ttnn.from_torch(torch.randn(1, 1, 64, 64).bfloat16(), device=device), layout=ttnn.TILE_LAYOUT
    ),
)
run(
    "idx4d",
    lambda: ttnn.embedding(
        ttnn.from_torch(torch.randint(0, 64, (1, 1, 1, 32)), dtype=ttnn.uint32, device=device),
        w(64, 64),
        layout=ttnn.TILE_LAYOUT,
    ),
)
ttnn.close_device(device)
