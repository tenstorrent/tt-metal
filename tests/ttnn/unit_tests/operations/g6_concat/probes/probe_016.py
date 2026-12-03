import torch, ttnn
from ttnn.operations.g6_concat import g6_concat

dev = ttnn.open_device(device_id=0)


def mk(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mc=None):
    if dtype in (ttnn.int32,):
        t = torch.randint(-1000, 1000, shape, dtype=torch.int32)
    elif dtype in (ttnn.uint32,):
        t = torch.randint(0, 1000, shape, dtype=torch.int32)
    else:
        t = torch.rand(shape)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=dev, memory_config=mc)


def check(tag, ins, dim, **kw):
    try:
        a = g6_concat(ins, dim, **kw)
        b = ttnn.concat(ins, dim, **kw)
        ta, tb = ttnn.to_torch(a), ttnn.to_torch(b)
        ok = (
            ta.shape == tb.shape
            and torch.equal(ta, tb)
            and list(a.padded_shape) == list(b.padded_shape)
            and a.memory_config() == b.memory_config()
        )
        print(
            "P:",
            tag,
            "OK"
            if ok
            else f"MISMATCH {ta.shape} {tb.shape} {a.padded_shape} {b.padded_shape} maxdiff={(ta.float()-tb.float()).abs().max() if ta.shape==tb.shape else None}",
        )
    except Exception as e:
        print("P:", tag, "EXC", str(e)[:300])


check("r1 tile", [mk([96]), mk([96])], 0)
check("r2 h unal", [mk([20, 32]), mk([20, 32])], 0)
check("r2 w unal", [mk([20, 4]), mk([20, 4])], 1)
check("r2 w unal multi", [mk([96, 100]), mk([96, 60]), mk([96, 7])], -1)
check("fp32 w unal", [mk([64, 100], ttnn.float32), mk([64, 60], ttnn.float32)], -1)
check("int32", [mk([32, 4], ttnn.int32), mk([32, 4], ttnn.int32)], 0)
check("uint32 w", [mk([1, 1, 4, 4], ttnn.uint32), mk([1, 1, 4, 4], ttnn.uint32)], -1)
check("r5 tile", [mk([1, 2, 3, 32, 32]), mk([1, 2, 3, 32, 32])], 1)
check("rm w", [mk([1, 1, 8, 128], layout=ttnn.ROW_MAJOR_LAYOUT)] * 2, -1)
check("rm r1", [mk([5], layout=ttnn.ROW_MAJOR_LAYOUT), mk([7], layout=ttnn.ROW_MAJOR_LAYOUT)], 0)
check("rm h", [mk([1, 1, 8, 64], layout=ttnn.ROW_MAJOR_LAYOUT), mk([1, 1, 3, 64], layout=ttnn.ROW_MAJOR_LAYOUT)], 2)
check("many", [mk([1]) for _ in range(100)], 0)
check("zero", [mk([1, 1, 8, 64], layout=ttnn.ROW_MAJOR_LAYOUT), mk([1, 1, 0, 64], layout=ttnn.ROW_MAJOR_LAYOUT)], 2)
check("bfp8 h unal", [mk([1, 1, 40, 64], ttnn.bfloat8_b), mk([1, 1, 50, 64], ttnn.bfloat8_b)], 2)
grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))})


def smc(shape, strat):
    return ttnn.create_sharded_memory_config(
        shape, core_grid=grid, strategy=strat, use_height_and_width_as_shard_shape=True
    )


check(
    "hs tile w",
    [mk([1, 1, 64, 64], mc=smc((32, 64), ttnn.ShardStrategy.HEIGHT))] * 2,
    3,
    memory_config=smc((32, 128), ttnn.ShardStrategy.HEIGHT),
)
check(
    "hs rm w",
    [
        mk([1, 1, 32, 32], layout=ttnn.ROW_MAJOR_LAYOUT, mc=smc((16, 32), ttnn.ShardStrategy.HEIGHT)),
        mk([1, 1, 32, 16], layout=ttnn.ROW_MAJOR_LAYOUT, mc=smc((16, 16), ttnn.ShardStrategy.HEIGHT)),
    ],
    3,
    memory_config=smc((16, 48), ttnn.ShardStrategy.HEIGHT),
)
check(
    "ws rm h",
    [mk([1, 1, 32, 64], layout=ttnn.ROW_MAJOR_LAYOUT, mc=smc((32, 32), ttnn.ShardStrategy.WIDTH))] * 2,
    2,
    memory_config=smc((64, 32), ttnn.ShardStrategy.WIDTH),
)
check(
    "ws tile h",
    [mk([1, 1, 32, 64], mc=smc((32, 32), ttnn.ShardStrategy.WIDTH))] * 2,
    2,
    memory_config=smc((64, 32), ttnn.ShardStrategy.WIDTH),
)
g1 = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
hs = lambda s: ttnn.create_sharded_memory_config(
    s, ttnn.CoreGrid(x=1, y=1), ttnn.ShardStrategy.HEIGHT, ttnn.ShardOrientation.ROW_MAJOR
)
for G in (2, 4):
    check(
        f"groups{G} rm",
        [
            mk([1, 1, 1, 32], layout=ttnn.ROW_MAJOR_LAYOUT, mc=hs((1, 1, 1, 32))),
            mk([1, 1, 1, 64], layout=ttnn.ROW_MAJOR_LAYOUT, mc=hs((1, 1, 1, 64))),
        ],
        3,
        memory_config=hs((1, 1, 1, 96)),
        groups=G,
    )
    check(
        f"groups{G} tile",
        [mk([1, 1, 32, 64], mc=hs((1, 1, 32, 64))), mk([1, 1, 32, 64], mc=hs((1, 1, 32, 64)))],
        3,
        memory_config=hs((1, 1, 32, 128)),
        groups=G,
    )
    check(
        f"groups{G} bfp8",
        [
            mk([1, 1, 32, 64], ttnn.bfloat8_b, mc=hs((1, 1, 32, 64))),
            mk([1, 1, 32, 64], ttnn.bfloat8_b, mc=hs((1, 1, 32, 64))),
        ],
        3,
        memory_config=hs((1, 1, 32, 128)),
        groups=G,
    )
check(
    "subgrid",
    [mk([1, 1, 32, 64]), mk([1, 1, 32, 96])],
    3,
    sub_core_grids=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(4, 7))}),
)
check("prod", [mk([1, 4096, 512])] * 4, 0)
