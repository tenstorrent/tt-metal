import torch, ttnn, sys

sys.path.insert(0, ".")
from eval.sharding import auto_shard_config

dev = ttnn.open_device(device_id=0)
T, R = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT


def mk(shape, layout, dtype, mem):
    t = torch.ones(shape).bfloat16().float()
    return t, ttnn.from_torch(t, dtype=dtype, layout=layout, device=dev, memory_config=mem)


def show(name, f):
    try:
        x, y = f()
        mc = y.memory_config()
        print(
            f"OK {name}: {list(x.shape)}->{list(y.shape)}/{list(y.padded_shape)} view={y.buffer_address()==x.buffer_address()} MC {mc}"
        )
        return y
    except Exception as e:
        print(f"ERR {name}: {type(e).__name__}: {str(e).splitlines()[0][:300]}")


# values of view path
t, x = mk((1, 1, 18, 13), T, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
y = ttnn.pad(x, [1, 1, 32, 32], [0, 0, 0, 0], value=7)
print("VAL view v7:", ttnn.to_torch(y)[0, 0, 17:20, 11:15].tolist(), "input after:", ttnn.to_torch(x).shape)
t, x = mk((2, 8), T, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
y = ttnn.pad(x, [(0, 25), (0, 1)], value=5)
print("VAL view [2,8]->[27,9] v5:", ttnn.to_torch(y)[0:4, 6:9].tolist(), y.buffer_address() == x.buffer_address())
# golden sharded refusal
mc = auto_shard_config([1, 196, 128], ttnn.TensorMemoryLayout.HEIGHT_SHARDED, layout=T, dtype=ttnn.bfloat16, device=dev)
print("MC golden in", mc)
show(
    "golden sharded",
    lambda: (lambda t, x: (x, ttnn.pad(x, [[0, 60], [0, 0]], value=0)))(*mk((1, 196, 128), T, ttnn.bfloat16, mc)),
)
# stickwise: height sharded RM no memory_config
for shp, pts, grid in [
    ((1, 1, 1, 4), (1, 1, 1, 16), (1, 1)),
    ((1, 1, 192, 4), (1, 1, 192, 16), (8, 8)),
    ((1, 1, 2, 4), (1, 1, 4, 8), (1, 2)),
    ((1, 2, 3, 4), (1, 2, 32, 32), (1, 6)),
]:
    imc = ttnn.create_sharded_memory_config(
        shp, core_grid=ttnn.CoreGrid(x=grid[0], y=grid[1]), strategy=ttnn.ShardStrategy.HEIGHT
    )

    def f(shp=shp, pts=pts, imc=imc):
        t = torch.ones(shp)
        x = ttnn.from_torch(t, dtype=ttnn.int32, layout=R, device=dev)
        x = ttnn.interleaved_to_sharded(x, imc, keep_l1_aligned=True)
        print("MC in", x.memory_config(), x.buffer_aligned_page_size())
        return x, ttnn.pad(x, pts, [0, 0, 0, 0], 3.0)

    show(f"stickwise {shp}->{pts}", f)
# tile height sharded in, no mem cfg, pad W
mc = ttnn.create_sharded_memory_config(
    (1, 1, 64, 64), core_grid=ttnn.CoreGrid(y=1, x=2), strategy=ttnn.ShardStrategy.HEIGHT
)
show(
    "tile hs pad w",
    lambda: (lambda t, x: (x, ttnn.pad(x, [[0, 0], [0, 0], [0, 0], [0, 32]], value=1.5)))(
        *mk((1, 1, 64, 64), T, ttnn.bfloat16, mc)
    ),
)
show(
    "tile hs pad h",
    lambda: (lambda t, x: (x, ttnn.pad(x, [[0, 0], [0, 0], [0, 32], [0, 0]], value=1.5)))(
        *mk((1, 1, 64, 64), T, ttnn.bfloat16, mc)
    ),
)
# sub core grids errors
scg = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))])
show(
    "scg singlecore",
    lambda: (
        lambda t, x: (
            x,
            ttnn.pad(x, padding=((0, 0), (0, 0), (0, 32), (0, 32)), value=0, use_multicore=False, sub_core_grids=scg),
        )
    )(*mk((1, 1, 32, 32), T, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)),
)
hs = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(
        ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))]),
        (4, 64),
        ttnn.ShardOrientation.ROW_MAJOR,
    ),
)
show(
    "scg sharded",
    lambda: (
        lambda t, x: (
            x,
            ttnn.pad(x, padding=((0, 0), (0, 0), (0, 32), (0, 0)), value=0, use_multicore=True, sub_core_grids=scg),
        )
    )(*mk((1, 1, 64, 64), R, ttnn.bfloat16, hs)),
)
show(
    "scg rm ok",
    lambda: (
        lambda t, x: (
            x,
            ttnn.pad(x, padding=((0, 0), (0, 0), (0, 32), (0, 5)), value=0, use_multicore=True, sub_core_grids=scg),
        )
    )(*mk((1, 1, 64, 64), R, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)),
)
show(
    "zero vol",
    lambda: (lambda t, x: (x, ttnn.pad(x, [[0, 0], [0, 0], [0, 0], [0, 32]], 0.0)))(
        *mk((0, 1, 32, 32), T, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
    ),
)
show(
    "zero pad memcfg L1",
    lambda: (lambda t, x: (x, ttnn.pad(x, [[0, 0], [0, 0]], 0.0, memory_config=ttnn.L1_MEMORY_CONFIG)))(
        *mk((1, 1, 32, 32), T, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
    ),
)
show(
    "tile view memcfg L1",
    lambda: (lambda t, x: (x, ttnn.pad(x, [[0, 0], [0, 4]], 0.0, memory_config=ttnn.L1_MEMORY_CONFIG)))(
        *mk((1, 1, 18, 13), T, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
    ),
)
show("rank1 nd", lambda: None)
ttnn.close_device(dev)
