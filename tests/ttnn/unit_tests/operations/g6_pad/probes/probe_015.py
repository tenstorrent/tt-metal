import torch, ttnn

dev = ttnn.open_device(device_id=0)
T, R = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT


def short(mc):
    s = mc.shard_spec
    nd = mc.nd_shard_spec
    return f"{mc.memory_layout} {mc.buffer_type} shard={None if s is None else (list(s.shape), s.grid, s.orientation)} nd={None if nd is None else list(nd.shard_shape)}"


def show(name, shape, layout, mc, padding):
    try:
        t = torch.ones(shape)
        x = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=layout, device=dev, memory_config=mc)
        y = ttnn.pad(x, padding, 0.0)
        print(f"OK {name}: {shape} {short(x.memory_config())} -> {list(y.shape)} {short(y.memory_config())}")
    except Exception as e:
        print(f"ERR {name}: {type(e).__name__}: {str(e)[:400]}")


g2 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})
g4 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 1))})


def leg(ml, shard, grid=g2):
    return ttnn.MemoryConfig(ml, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard, ttnn.ShardOrientation.ROW_MAJOR))


HS, WS, BS = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)
for lay, ln in [(T, "T"), (R, "R")]:
    show(f"{ln} WS padH", [1, 1, 64, 128], lay, leg(WS, [64, 64]), [(0, 32), (0, 0)])
    show(f"{ln} WS padW", [1, 1, 64, 128], lay, leg(WS, [64, 64]), [(0, 0), (0, 64)])
    show(f"{ln} BS padH", [1, 1, 64, 128], lay, leg(BS, [32, 64], g4), [(0, 32), (0, 0)])
    show(f"{ln} BS padW", [1, 1, 64, 128], lay, leg(BS, [32, 64], g4), [(0, 0), (0, 64)])
    show(f"{ln} HS padH", [1, 1, 64, 128], lay, leg(HS, [32, 128]), [(0, 32), (0, 0)])
    show(f"{ln} HS padH64", [1, 1, 64, 128], lay, leg(HS, [32, 128], g4), [(0, 32), (0, 0)])
    show(f"{ln} HS padC", [1, 1, 64, 128], lay, leg(HS, [32, 128], g4), [(0, 1), (0, 0), (0, 0)])
    nd = ttnn.MemoryConfig(
        buffer_type=ttnn.BufferType.L1,
        nd_shard_spec=ttnn.NdShardSpec(
            shard_shape=[1, 1, 32, 64], grid=g4, orientation=ttnn.ShardOrientation.ROW_MAJOR
        ),
    )
    show(f"{ln} ND padH", [1, 1, 64, 128], lay, nd, [(0, 32), (0, 0)])
    show(f"{ln} ND padW", [1, 1, 64, 128], lay, nd, [(0, 0), (0, 64)])
    show(f"{ln} ND padC", [1, 1, 64, 128], lay, nd, [(0, 1), (0, 0), (0, 0)])
show("R HS padH odd", [1, 1, 10, 16], R, leg(HS, [5, 16]), [(0, 3), (0, 0)])
show("R HS padW odd", [1, 1, 10, 16], R, leg(HS, [5, 16]), [(0, 0), (0, 3)])
ttnn.close_device(dev)
