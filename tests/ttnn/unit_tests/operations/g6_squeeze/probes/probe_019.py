import torch, ttnn

dev = ttnn.open_device(device_id=0)
R, T = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
HS, WS, BS = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)


def mcs(m):
    if m.shard_spec is None:
        return f"{m.memory_layout} {m.buffer_type}"
    s = m.shard_spec
    nd = m.nd_shard_spec
    return f"{str(m.memory_layout).split('.')[-1]} {list(s.shape)} grid={s.grid} nd={list(nd.shard_shape) if nd else None} {str(nd.shard_distribution_strategy).split('.')[-1] if nd else ''}"


cases = [
    ((2, 64, 1), 2, T, HS, [64, 32], (2, 1)),
    ((2, 64, 1), 2, T, WS, [128, 32], (2, 1)),
    ((2, 64, 1), 2, T, BS, [64, 32], (2, 1)),
    ((4, 64, 1), 2, T, HS, [64, 32], (4, 1)),
    ((4, 64, 1), 2, T, HS, [128, 32], (2, 1)),
    ((4, 64, 1), 2, T, HS, [64, 32], (2, 2)),
    ((8, 1, 64), 1, T, HS, [32, 64], (8, 1)),
    ((8, 1, 64), 1, T, WS, [256, 32], (2, 1)),
    ((64, 1, 128), 1, T, HS, [256, 128], (8, 1)),
    ((64, 1, 128), 1, T, BS, [256, 64], (2, 8)),
    ((2, 64, 1), 2, R, HS, [64, 32], (2, 1)),
    ((4, 64, 1), 2, R, HS, [64, 16], (4, 1)),
    ((4, 64, 1), 2, R, HS, [128, 8], (2, 1)),
    ((2, 64, 1), 2, R, WS, [128, 32], (2, 1)),
    ((2, 64, 1), 2, R, BS, [64, 32], (2, 1)),
    ((1, 256, 1), 2, R, HS, [64, 8], (4, 1)),
    ((1, 256, 1), 2, T, HS, [64, 32], (4, 1)),
]
for shape, d, L, strat, ss, (cx, cy) in cases:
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
        )
    except Exception as e:
        print("X sq", shape, L, strat, ss, str(e).splitlines()[0][-100:])
ttnn.close_device(dev)
