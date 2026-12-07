import ttnn, torch
from ttnn.operations.g6_ones import g6_ones

dev = ttnn.open_device(device_id=0)


def cmp(label, *a, **k):
    try:
        s = ttnn.ones(*a, **k)
        se = None
    except Exception as e:
        s = None
        se = type(e).__name__
    try:
        o = g6_ones(*a, **k)
        oe = None
    except Exception as e:
        o = None
        oe = type(e).__name__ + ": " + str(e)[:200].replace("\n", " ")
    if s is None or o is None:
        ok = se is not None and oe is not None and se == oe.split(":")[0]
        print("P", "OK " if ok else "BAD", label, se, "|", oe)
        return
    pr = []
    for t in (s, o):
        d = (list(t.shape), list(t.padded_shape), t.dtype, t.layout, ttnn.is_tensor_storage_on_device(t))
        if d[-1]:
            d += (str(t.memory_config()),)
        pr.append(d)
    ts, to = ttnn.to_torch(s), ttnn.to_torch(o)
    eq = pr[0] == pr[1] and ts.dtype == to.dtype and torch.equal(ts, to)
    print("P", "OK " if eq else "BAD", label, "" if eq else (pr, ts.flatten()[:4], to.flatten()[:4]))


cmp("default", (32, 32), device=dev)
cmp("tile_only", (1, 32), device=dev, layout=ttnn.TILE_LAYOUT)
cmp("positional5", (32, 32), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
cmp("rank1", [32], layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
cmp("host", (3, 5))
for dt in [
    ttnn.bfloat16,
    ttnn.float32,
    ttnn.bfloat8_b,
    ttnn.bfloat4_b,
    ttnn.uint8,
    ttnn.uint16,
    ttnn.uint32,
    ttnn.int32,
    ttnn.int8,
]:
    for lay in [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
        for mc in [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG]:
            for shp in [(2, 64, 96), (3, 5, 7)]:
                cmp(f"{dt} {lay} {mc.buffer_type} {shp}", shp, dtype=dt, layout=lay, device=dev, memory_config=mc)
for r in [(), (0,), (5,), (0, 32), (1, 2, 3, 4, 5)]:
    for lay in [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT]:
        cmp(f"rank {r} {lay}", r, dtype=ttnn.bfloat16, layout=lay, device=dev)
hs = ttnn.create_sharded_memory_config(
    (64, 64), ttnn.CoreGrid(x=2, y=1), ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=True
)
for dt in [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32]:
    cmp(f"hs_tile {dt}", (128, 64), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=hs)
    cmp(f"hs_tile_uneven {dt}", (96, 64), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=hs)
cmp("hs_rm", (128, 64), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=hs)
cmp("hs_rm_uneven", (100, 64), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=hs)
ws = ttnn.create_sharded_memory_config((64, 128), ttnn.CoreGrid(x=2, y=1), ttnn.ShardStrategy.WIDTH)
cmp("ws", (64, 128), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ws)
bs = ttnn.create_sharded_memory_config((128, 128), ttnn.CoreGrid(x=2, y=2), ttnn.ShardStrategy.BLOCK)
cmp("bs", (128, 128), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=bs)
dsh = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.BufferType.DRAM,
    ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 0))}),
        [32, 64],
        ttnn.ShardOrientation.ROW_MAJOR,
    ),
)
cmp("dram_hs", (128, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=dsh)
cmp("dram_hs_uneven", (100, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=dsh)
nd = ttnn.MemoryConfig(
    ttnn.BufferType.L1,
    ttnn.NdShardSpec(
        ttnn.Shape([1, 32, 32]), ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})
    ),
)
cmp("nd_l1", (3, 64, 96), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=nd)
ndd = ttnn.MemoryConfig(
    ttnn.BufferType.DRAM,
    ttnn.NdShardSpec(
        ttnn.Shape([1, 32, 32]), ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(4, 0), ttnn.CoreCoord(7, 0))})
    ),
)
cmp("nd_dram", (3, 64, 96), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ndd)
cmp("err_bfp8_rm", (64, 64), dtype=ttnn.bfloat8_b, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
cmp("err_int", 32, device=dev)
cmp("err_float", (32.0, 32), device=dev)
cmp("err_out", (32, 32), device=dev, out=None)
cmp("err_hs_const", (64, 64), layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG)
cmp("bool", (True, 32), device=dev)
cmp("torch_size", torch.Size([2, 32]), device=dev)
cmp("shape_obj", ttnn.Shape([2, 32, 32]), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
ttnn.close_device(dev)
