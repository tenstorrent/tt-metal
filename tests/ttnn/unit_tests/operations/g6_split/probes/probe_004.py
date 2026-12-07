import torch, ttnn

dev = ttnn.open_device(device_id=0)
L1 = ttnn.L1_MEMORY_CONFIG
DRAM = ttnn.DRAM_MEMORY_CONFIG
TL = ttnn.TensorMemoryLayout
BT = ttnn.BufferType


def smc(mc):
    s = f"{str(mc.memory_layout).split('.')[-1][:6]},{str(mc.buffer_type).split('.')[-1]}"
    if mc.shard_spec is not None:
        ss = mc.shard_spec
        s += f" grid={ss.grid} shape={list(ss.shape)} or={str(ss.orientation).split('.')[-1]}"
    if mc.nd_shard_spec is not None and mc.shard_spec is None:
        s += f" nd={mc.nd_shard_spec}"
    return s


def E(name, f):
    try:
        print("OK", name, f(), flush=True)
    except Exception as e:
        print("ERR", name, type(e).__name__, str(e).splitlines()[0][:220], flush=True)


def crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def mk(lay, grid, shp, bt=BT.L1, ori=ttnn.ShardOrientation.ROW_MAJOR):
    return ttnn.MemoryConfig(lay, bt, ttnn.ShardSpec(grid, shp, ori))


def run(name, shape, ss, dim, in_mc, layout=ttnn.TILE_LAYOUT, **kw):
    def f():
        x = torch.randn(shape).bfloat16()
        xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=dev, memory_config=in_mc)
        outs = ttnn.split(xt, ss, dim, **kw)
        ref = torch.split(x, ss, dim)
        eq = all(torch.equal(ttnn.to_torch(o), r) for o, r in zip(outs, ref))
        return f"eq={eq} " + " | ".join(smc(o.memory_config()) + f" pad={list(o.padded_shape)}" for o in outs[:3])

    E(name, f)


run("H in default, split W", [128, 64], 32, -1, mk(TL.HEIGHT_SHARDED, crs(0, 0, 0, 3), [32, 64]))
run("H in default, split H", [128, 64], 32, 0, mk(TL.HEIGHT_SHARDED, crs(0, 0, 0, 3), [32, 64]))
run("H in default, split H 64", [128, 64], 64, 0, mk(TL.HEIGHT_SHARDED, crs(0, 0, 0, 3), [32, 64]))
run(
    "H in default, split W rm",
    [128, 64],
    32,
    -1,
    mk(TL.HEIGHT_SHARDED, crs(0, 0, 0, 3), [32, 64]),
    layout=ttnn.ROW_MAJOR_LAYOUT,
)
run(
    "H in default, split W 16 rm",
    [128, 64],
    16,
    -1,
    mk(TL.HEIGHT_SHARDED, crs(0, 0, 0, 3), [32, 64]),
    layout=ttnn.ROW_MAJOR_LAYOUT,
)
run("W in default, split W", [64, 128], 64, -1, mk(TL.WIDTH_SHARDED, crs(0, 0, 3, 0), [64, 32]))
run("W in default, split W 32", [64, 128], 32, -1, mk(TL.WIDTH_SHARDED, crs(0, 0, 3, 0), [64, 32]))
run("W in default, split H", [64, 128], 32, 0, mk(TL.WIDTH_SHARDED, crs(0, 0, 3, 0), [64, 32]))
run("B in default, split W", [128, 128], 64, -1, mk(TL.BLOCK_SHARDED, crs(0, 0, 1, 1), [64, 64]))
run("B in default, split H", [128, 128], 64, 0, mk(TL.BLOCK_SHARDED, crs(0, 0, 1, 1), [64, 64]))
run("B in default, split W sub", [64, 64], 32, -1, mk(TL.BLOCK_SHARDED, crs(0, 0, 1, 1), [32, 32]))
run(
    "H col major",
    [128, 64],
    32,
    -1,
    mk(TL.HEIGHT_SHARDED, crs(0, 0, 0, 3), [32, 64], ori=ttnn.ShardOrientation.COL_MAJOR),
)
run("DRAM H in", [128, 64], 32, -1, mk(TL.HEIGHT_SHARDED, crs(0, 0, 3, 0), [32, 64], bt=BT.DRAM))
run("H in uneven split", [128, 96], 64, -1, mk(TL.HEIGHT_SHARDED, crs(0, 0, 0, 3), [32, 96]))
run("H in list split", [128, 96], [32, 64], -1, mk(TL.HEIGHT_SHARDED, crs(0, 0, 0, 3), [32, 96]))
run("H in uneven H shards", [96, 64], 32, -1, mk(TL.HEIGHT_SHARDED, crs(0, 0, 0, 3), [32, 64]))
run("H in split nonalign", [128, 64], 20, -1, mk(TL.HEIGHT_SHARDED, crs(0, 0, 0, 3), [32, 64]))
run("H in 4d split C", [1, 4, 32, 64], 1, 1, mk(TL.HEIGHT_SHARDED, crs(0, 0, 0, 3), [32, 64]))
run("int to H nospec", [128, 64], 32, -1, L1, memory_config=ttnn.MemoryConfig(TL.HEIGHT_SHARDED, BT.L1))
run("int to W nospec", [64, 128], 64, -1, L1, memory_config=ttnn.MemoryConfig(TL.WIDTH_SHARDED, BT.L1))
run("int to B nospec", [64, 128], 64, -1, L1, memory_config=ttnn.MemoryConfig(TL.BLOCK_SHARDED, BT.L1))
run("int to B nospec big", [256, 512], 128, -1, L1, memory_config=ttnn.MemoryConfig(TL.BLOCK_SHARDED, BT.L1))
run("int to H nospec big", [1024, 64], 32, -1, L1, memory_config=ttnn.MemoryConfig(TL.HEIGHT_SHARDED, BT.L1))
run("int to H nospec 3d", [3, 100, 64], 32, -1, L1, memory_config=ttnn.MemoryConfig(TL.HEIGHT_SHARDED, BT.L1))
run("int to W nospec big", [64, 4096], 2048, -1, L1, memory_config=ttnn.MemoryConfig(TL.WIDTH_SHARDED, BT.L1))
run(
    "int to H nospec rm",
    [128, 64],
    32,
    -1,
    L1,
    layout=ttnn.ROW_MAJOR_LAYOUT,
    memory_config=ttnn.MemoryConfig(TL.HEIGHT_SHARDED, BT.L1),
)
run("int to H nospec DRAM", [128, 64], 32, -1, L1, memory_config=ttnn.MemoryConfig(TL.HEIGHT_SHARDED, BT.DRAM))
run(
    "H to B nospec",
    [128, 128],
    64,
    -1,
    mk(TL.HEIGHT_SHARDED, crs(0, 0, 0, 3), [32, 128]),
    memory_config=ttnn.MemoryConfig(TL.BLOCK_SHARDED, BT.L1),
)
run(
    "H to H nospec",
    [128, 64],
    32,
    -1,
    mk(TL.HEIGHT_SHARDED, crs(0, 0, 0, 3), [32, 64]),
    memory_config=ttnn.MemoryConfig(TL.HEIGHT_SHARDED, BT.L1),
)
run(
    "B to B nospec",
    [128, 128],
    64,
    -1,
    mk(TL.BLOCK_SHARDED, crs(0, 0, 1, 1), [64, 64]),
    memory_config=ttnn.MemoryConfig(TL.BLOCK_SHARDED, BT.L1),
)
run("int to H explicit", [128, 64], 32, -1, L1, memory_config=mk(TL.HEIGHT_SHARDED, crs(0, 0, 0, 3), [32, 32]))
run("int to H explicit wrong", [128, 64], 32, -1, L1, memory_config=mk(TL.HEIGHT_SHARDED, crs(0, 0, 0, 3), [32, 64]))
run("int to H explicit uneven", [128, 64], 32, -1, L1, memory_config=mk(TL.HEIGHT_SHARDED, crs(0, 0, 0, 2), [64, 32]))
run("H to L1", [128, 64], 32, -1, mk(TL.HEIGHT_SHARDED, crs(0, 0, 0, 3), [32, 64]), memory_config=L1)
run("L1 default", [128, 64], 32, -1, L1)
ttnn.close_device(dev)
