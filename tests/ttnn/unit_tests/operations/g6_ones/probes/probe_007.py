import ttnn, torch

dev = ttnn.open_device(device_id=0)


def desc(t):
    if not isinstance(t, ttnn.Tensor):
        return repr(t)
    s = f"shape={list(t.shape)} pad={list(t.padded_shape)} dtype={t.dtype} layout={t.layout} ondev={ttnn.is_tensor_storage_on_device(t)}"
    if ttnn.is_tensor_storage_on_device(t):
        mc = t.memory_config()
        s += f" mem={mc}"
    try:
        tt = ttnn.to_torch(t)
        s += f" vals={tt.dtype} uniq={torch.unique(tt.float()).tolist()[:4]}"
    except Exception as e:
        s += f" to_torch_err={type(e).__name__}"
    return s


def run(label, *a, **k):
    try:
        print("P", label, "->", desc(ttnn.ones(*a, **k)))
    except Exception as e:
        print("P", label, "-> ERR", type(e).__name__, str(e).replace("\n", " | ")[:300])


run("bfp8_nolayout_dev", (64, 64), dtype=ttnn.bfloat8_b, device=dev)
run("int_shape", 32, device=dev)
run("torch_size", torch.Size([2, 32]), device=dev)
run("unknown_kw", (32, 32), device=dev, foo=1)
run("queue_id", (32, 32), device=dev, queue_id=0)
run("float_dim", (32.0, 32), device=dev)
run("bool_dim", (True, 32), device=dev)
run("six_positional", (32, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG, None)
run("dtype_torch", (32, 32), dtype=torch.bfloat16, device=dev)
run(
    "mem_l1_hs_const", (64, 64), layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG
)
hs = ttnn.create_sharded_memory_config(
    (64, 64), ttnn.CoreGrid(x=2, y=1), ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
)
run("hs_tile", (128, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=hs)
run("hs_tile_uneven", (96, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=hs)
run("hs_rm", (128, 64), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=hs)
run("hs_rm_uneven", (100, 64), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=hs)
run("hs_bfp8", (128, 64), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=hs)
ss = ttnn.ShardSpec(
    ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
    [32, 64],
    ttnn.ShardOrientation.ROW_MAJOR,
)
dsh = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.BufferType.DRAM,
    ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        [32, 64],
        ttnn.ShardOrientation.ROW_MAJOR,
    ),
)
run("dram_hs", (128, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=dsh)
try:
    nd = ttnn.MemoryConfig(
        ttnn.BufferType.L1,
        ttnn.NdShardSpec(
            ttnn.Shape([1, 32, 32]), ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
        ),
    )
    run("nd_l1", (3, 64, 96), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=nd)
    ndd = ttnn.MemoryConfig(
        ttnn.BufferType.DRAM,
        ttnn.NdShardSpec(
            ttnn.Shape([1, 32, 32]), ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))})
        ),
    )
    run("nd_dram", (3, 64, 96), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ndd)
except Exception as e:
    print("P nd build err", e)
t = ttnn.ones((128, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=hs)
b = t.buffer() if hasattr(t, "buffer") else None
print("P tensor attrs", [a for a in dir(t) if "buffer" in a or "shard" in a])
print(
    "P l1align",
    ttnn.get_l1_alignment() if hasattr(ttnn, "get_l1_alignment") else None,
    "dram",
    ttnn.get_dram_alignment(),
)
print("P spec attrs", [a for a in dir(t.spec) if not a.startswith("_")])
z = ttnn.ones((0, 32), device=dev)
print("P zero buffer addr", z.buffer_address() if hasattr(z, "buffer_address") else None, z.buffer_num_pages())
ttnn.close_device(dev)
