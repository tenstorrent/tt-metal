import torch, ttnn

dev = ttnn.open_device(device_id=0)


def show(tag, x, o):
    print(
        tag,
        "| in",
        tuple(x.shape),
        tuple(x.padded_shape),
        x.dtype,
        x.layout,
        x.memory_config().memory_layout,
        x.memory_config().shard_spec.shape if x.memory_config().shard_spec else None,
        "| out",
        tuple(o.shape),
        tuple(o.padded_shape),
        o.dtype,
        o.layout,
        o.memory_config(),
        "pagesz",
        o.buffer_page_size() if hasattr(o, "buffer_page_size") else None,
    )


# bh_alignment forms
for shape, strat, grid in [
    ([1, 1, 2, 16], ttnn.ShardStrategy.WIDTH, ttnn.CoreGrid(y=1, x=1)),
    ([1, 1, 2, 16], ttnn.ShardStrategy.WIDTH, ttnn.CoreGrid(y=2, x=1)),
    ([1, 1, 32, 16], ttnn.ShardStrategy.HEIGHT, ttnn.CoreGrid(y=2, x=1)),
    ([1, 1, 64, 16], ttnn.ShardStrategy.HEIGHT, ttnn.CoreGrid(y=2, x=1)),
]:
    t = torch.randn(shape, dtype=torch.bfloat16)
    sc = ttnn.create_sharded_memory_config(
        shape=shape,
        core_grid=grid,
        strategy=strat,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=False,
    )
    x = ttnn.from_torch(
        t, device=dev, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG, dtype=ttnn.bfloat16
    )
    xs = ttnn.interleaved_to_sharded(x, sc, keep_l1_aligned=True)
    print("  in page", xs.buffer_page_size(), xs.buffer_aligned_page_size(), xs.memory_config())
    o = ttnn.sharded_to_interleaved(xs, ttnn.DRAM_MEMORY_CONFIG)
    show("bh", xs, o)
    print("   eq", torch.equal(ttnn.to_torch(o), t))
# oob wider than row
for ml, ss, g in [
    (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (32, 96), (1, 2)),
    (ttnn.TensorMemoryLayout.BLOCK_SHARDED, (32, 32), (6, 2)),
]:
    t = torch.rand([1, 1, 64, 90], dtype=torch.bfloat16)
    cg = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g[0] - 1, g[1] - 1))})
    mc = ttnn.MemoryConfig(ml, ttnn.BufferType.L1, ttnn.ShardSpec(cg, ss, ttnn.ShardOrientation.ROW_MAJOR))
    x = ttnn.from_torch(t, device=dev, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=mc)
    print("  in page", x.buffer_page_size(), x.buffer_aligned_page_size())
    o = ttnn.sharded_to_interleaved(x, ttnn.DRAM_MEMORY_CONFIG)
    show("oob", x, o)
# fp32 tile + output_dtype
t = torch.randn([1, 1, 32, 32])
mc = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))}),
        (32, 32),
        ttnn.ShardOrientation.ROW_MAJOR,
    ),
)
x = ttnn.from_torch(t, device=dev, layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32, memory_config=mc)
o = ttnn.sharded_to_interleaved(x, ttnn.L1_MEMORY_CONFIG, ttnn.bfloat8_b)
show("fp32->bf8b", x, o)
o2 = ttnn.sharded_to_interleaved(x, ttnn.L1_MEMORY_CONFIG, output_dtype=ttnn.bfloat8_b)
show("kw", x, o2)
ref = ttnn.to_torch(ttnn.from_torch(t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT))
print("   bf8b host-quantize eq:", torch.equal(ttnn.to_torch(o), ref), (ttnn.to_torch(o) - ref).abs().max())
o3 = ttnn.sharded_to_interleaved(x, memory_config=ttnn.DRAM_MEMORY_CONFIG)
show("kwmc", x, o3)
try:
    o4 = ttnn.sharded_to_interleaved(x)
    show("nomc", x, o4)
except Exception as e:
    print("nomc err", str(e)[:200])
try:
    o5 = ttnn.sharded_to_interleaved(x, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat16)
    show("fp32->bf16", x, o5)
    print("  bf16 eq", torch.equal(ttnn.to_torch(o5), t.bfloat16()))
except Exception as e:
    print("bf16 err", str(e)[:200])
# block tile
t = torch.rand((1, 1, 64, 2048), dtype=torch.bfloat16)
x = ttnn.from_torch(
    t,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.create_sharded_memory_config(
        t.shape, core_grid=ttnn.CoreGrid(y=2, x=4), strategy=ttnn.ShardStrategy.BLOCK
    ),
)
o = ttnn.sharded_to_interleaved(x, ttnn.DRAM_MEMORY_CONFIG)
show("block", x, o)
ttnn.close_device(dev)
