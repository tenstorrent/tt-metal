import torch, ttnn

dev = ttnn.open_device(device_id=0)
R, T = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
HS, WS, BS = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)


def mcs(m):
    s = m.shard_spec
    nd = m.nd_shard_spec
    return (
        f"{str(m.memory_layout).split('.')[-1]} {list(s.shape)} grid={s.grid} nd={list(nd.shard_shape) if nd else None}"
    )


for shape, d, L, strat, ss, (cx, cy) in [
    ((2, 64, 1), 2, T, WS, [128, 32], (1, 1)),
    ((2, 64, 1), 2, R, WS, [128, 32], (1, 1)),
    ((8, 1, 64), 1, T, WS, [256, 32], (3, 1)),
    ((8, 1, 96), 1, T, WS, [256, 32], (4, 1)),
    ((8, 64, 1), 2, T, HS, [128, 32], (8, 1)),
    ((3, 64, 1), 2, R, HS, [32, 8], (6, 1)),
    ((1, 64, 1), 2, T, HS, [32, 32], (2, 1)),
]:
    g = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(cx - 1, cy - 1))})
    mc = ttnn.MemoryConfig(strat, ttnn.BufferType.L1, ttnn.ShardSpec(g, ss, ttnn.ShardOrientation.ROW_MAJOR))
    try:
        x = ttnn.from_torch(torch.randn(shape), dtype=ttnn.bfloat16, layout=L, device=dev, memory_config=mc)
    except Exception as e:
        print("X build", shape, L, strat, ss, str(e).splitlines()[0][-80:])
        continue
    try:
        o = ttnn.squeeze(x, d)
        print(
            "S",
            shape,
            str(L).split(".")[-1],
            "IN",
            mcs(x.memory_config()),
            "pad",
            tuple(x.padded_shape),
            "-> OUT",
            tuple(o.shape),
            tuple(o.padded_shape),
            mcs(o.memory_config()),
            "vals",
            torch.equal(ttnn.to_torch(o), torch.squeeze(ttnn.to_torch(x), d)),
        )
    except Exception as e:
        print("X sq", shape, L, strat, ss, str(e).splitlines()[0][-100:])
ttnn.close_device(dev)
