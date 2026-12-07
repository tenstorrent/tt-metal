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
H = TL.HEIGHT_SHARDED
W = TL.WIDTH_SHARDED
B = TL.BLOCK_SHARDED
RM = ttnn.ROW_MAJOR_LAYOUT
run("H list equal3", [128, 96], [32, 32, 32], -1, mk(H, crs(0, 0, 0, 3), [32, 96]))
run("H list unequal tile ok", [128, 128], [32, 96], -1, mk(H, crs(0, 0, 0, 3), [32, 128]))
run("H int uneven tile ok", [128, 128], 96, -1, mk(H, crs(0, 0, 0, 3), [32, 128]))
run("H rm W8", [128, 64], 8, -1, mk(H, crs(0, 0, 0, 3), [32, 64]), layout=RM)
run("H rm W4", [128, 64], 4, -1, mk(H, crs(0, 0, 0, 3), [32, 64]), layout=RM)
run("H rm W2", [128, 64], 2, -1, mk(H, crs(0, 0, 0, 3), [32, 64]), layout=RM)
run("H rm W6", [128, 60], 6, -1, mk(H, crs(0, 0, 0, 3), [32, 60]), layout=RM)
run("H rm split H", [128, 64], 64, 0, mk(H, crs(0, 0, 0, 3), [32, 64]), layout=RM)
run("H rm split H 2core", [128, 64], 64, 0, mk(H, crs(0, 0, 0, 1), [64, 64]), layout=RM)
run("H tile split H 2core", [128, 64], 64, 0, mk(H, crs(0, 0, 0, 1), [64, 64]))
run("H tile split H 2core 3way", [192, 64], 64, 0, mk(H, crs(0, 0, 0, 1), [96, 64]))
run("H tile split dim0 3d", [4, 64, 64], 2, 0, mk(H, crs(0, 0, 0, 3), [64, 64]))
run("W split dim0 3d", [2, 64, 128], 1, 0, mk(W, crs(0, 0, 3, 0), [128, 32]))
run("W rm split W", [64, 128], 64, -1, mk(W, crs(0, 0, 3, 0), [64, 32]), layout=RM)
run("W rm split W 2", [64, 256], 128, -1, mk(W, crs(0, 0, 3, 0), [64, 64]), layout=RM)
run("W rm split H", [64, 128], 32, 0, mk(W, crs(0, 0, 3, 0), [64, 32]), layout=RM)
run("B rm split W", [128, 128], 64, -1, mk(B, crs(0, 0, 1, 1), [64, 64]), layout=RM)
run("int to H nospec 200rows", [6400, 64], 32, -1, DRAM, memory_config=ttnn.MemoryConfig(H, BT.L1))
run("int to H nospec 115rows", [3680, 64], 32, -1, DRAM, memory_config=ttnn.MemoryConfig(H, BT.L1))
run("int to W nospec 200cols", [32, 12800], 6400, -1, DRAM, memory_config=ttnn.MemoryConfig(W, BT.L1))
run("int to B nospec 20x20", [640, 1280], 640, -1, DRAM, memory_config=ttnn.MemoryConfig(B, BT.L1))
run("int to B nospec 3x13", [96, 832], 416, -1, DRAM, memory_config=ttnn.MemoryConfig(B, BT.L1))
run("int to B nospec rm", [64, 128], 64, -1, L1, layout=RM, memory_config=ttnn.MemoryConfig(B, BT.L1))
run("int to W nospec rm", [64, 128], 64, -1, L1, layout=RM, memory_config=ttnn.MemoryConfig(W, BT.L1))
run("int to H nospec rm nonal", [100, 64], 20, -1, L1, layout=RM, memory_config=ttnn.MemoryConfig(H, BT.L1))
run("int to H nospec tile nonal", [100, 64], 20, -1, L1, memory_config=ttnn.MemoryConfig(H, BT.L1))
run("int to W nospec tile nonal", [64, 100], 50, -1, L1, memory_config=ttnn.MemoryConfig(W, BT.L1))
run(
    "H to H nospec split H",
    [128, 64],
    32,
    0,
    mk(H, crs(0, 0, 0, 3), [32, 64]),
    memory_config=ttnn.MemoryConfig(H, BT.L1),
)
run("H to W nospec", [128, 128], 64, -1, mk(H, crs(0, 0, 0, 3), [32, 128]), memory_config=ttnn.MemoryConfig(W, BT.L1))
run(
    "H to H nospec DRAM",
    [128, 64],
    32,
    -1,
    mk(H, crs(0, 0, 0, 3), [32, 64]),
    memory_config=ttnn.MemoryConfig(H, BT.DRAM),
)
run(
    "H to H explicit",
    [128, 64],
    32,
    -1,
    mk(H, crs(0, 0, 0, 3), [32, 64]),
    memory_config=mk(H, crs(0, 0, 0, 1), [64, 32]),
)
run("int to H nospec rank1", [64], 32, 0, L1, memory_config=ttnn.MemoryConfig(H, BT.L1))
run("H in nonalign tile split W 48", [128, 96], 48, -1, mk(H, crs(0, 0, 0, 3), [32, 96]))
run("H in uint8 W", [128, 64], 32, -1, mk(H, crs(0, 0, 0, 3), [32, 64]))
run("zero vol mc", [0, 64], 32, -1, DRAM)
run("zero vol L1 sharded req", [0, 64], 32, -1, DRAM, memory_config=ttnn.MemoryConfig(H, BT.L1))
ttnn.close_device(dev)
