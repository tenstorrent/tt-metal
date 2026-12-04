import torch, ttnn, traceback
import sys, ttnn.operations.g6_sharded_to_interleaved

m = sys.modules["ttnn.operations.g6_sharded_to_interleaved.g6_sharded_to_interleaved"]
from ttnn.operations.g6_sharded_to_interleaved import g6_sharded_to_interleaved as g6

dev = ttnn.open_device(device_id=0)


def cmp(tag, x, *a, **k):
    try:
        ref = ttnn.sharded_to_interleaved(x, *a, **k)
        out = g6(x, *a, **k)
        meta = lambda t: (tuple(t.shape), tuple(t.padded_shape), t.dtype, t.layout, str(t.memory_config()))
        rt, ot = ttnn.to_torch(ref), ttnn.to_torch(out)
        bits = torch.equal(
            rt.view(torch.int16)
            if rt.dtype == torch.bfloat16
            else rt.view(torch.int32)
            if rt.dtype == torch.float32
            else rt,
            ot.view(torch.int16)
            if ot.dtype == torch.bfloat16
            else ot.view(torch.int32)
            if ot.dtype == torch.float32
            else ot,
        )
        print(tag, "meta", meta(ref) == meta(out), "bits", bits, m.last_plan()["derive_core_args"])
        if meta(ref) != meta(out):
            print("  ", meta(ref), meta(out))
    except Exception as e:
        print(tag, "ERR", repr(e)[:300])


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
    for o in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG):
        cmp(f"bh{shape}{grid}", xs, o)
for ml, ss, g in [
    (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (32, 96), (1, 2)),
    (ttnn.TensorMemoryLayout.BLOCK_SHARDED, (32, 32), (6, 2)),
    (ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (32, 32), (2, 8)),
]:
    shp = [1, 1, 64, 90] if ss != (32, 32) or g != (2, 8) else [1, 1, 320, 32]
    t = torch.rand(shp, dtype=torch.bfloat16)
    cg = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g[0] - 1, g[1] - 1))})
    for orient in (ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR):
        mc = ttnn.MemoryConfig(ml, ttnn.BufferType.L1, ttnn.ShardSpec(cg, ss, orient))
        try:
            x = ttnn.from_torch(t, device=dev, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=mc)
        except Exception as e:
            print("mk err", ml, orient)
            continue
        cmp(f"oob {ml} {ss} {orient}", x, ttnn.DRAM_MEMORY_CONFIG)
# group norm like: block RM col major 8x8
N, C, H, W = 1, 640, 1, 2048
t = torch.randn((N, 1, W * H, C), dtype=torch.bfloat16)
mc = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))}),
        (N * H * W // 8, C // 8),
        ttnn.ShardOrientation.COL_MAJOR,
    ),
)
x = ttnn.from_torch(t, device=dev, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=mc)
cmp("gn rm block col", x, ttnn.L1_MEMORY_CONFIG)
# fp32 tile width
t = torch.randn((1, 1, 32, 4096))
x = ttnn.from_torch(
    t,
    dtype=ttnn.float32,
    layout=ttnn.TILE_LAYOUT,
    device=dev,
    memory_config=ttnn.create_sharded_memory_config(
        (1, 1, 32, 4096), core_grid=ttnn.CoreGrid(y=1, x=8), strategy=ttnn.ShardStrategy.WIDTH
    ),
)
cmp("fp32 width", x, ttnn.DRAM_MEMORY_CONFIG)
# block tile row & col major
for orient in (ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR):
    t = torch.rand((1, 1, 128, 1024), dtype=torch.bfloat16)
    x = ttnn.from_torch(
        t,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.create_sharded_memory_config(
            t.shape, core_grid=ttnn.CoreGrid(y=2, x=4), strategy=ttnn.ShardStrategy.BLOCK, orientation=orient
        ),
    )
    cmp(f"block tile {orient}", x, ttnn.DRAM_MEMORY_CONFIG)
    cmp(f"block tile nomc {orient}", x)
# convert
t = torch.randn([1, 1, 64, 64])
mc = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 1))}),
        (32, 64),
        ttnn.ShardOrientation.ROW_MAJOR,
    ),
)
x = ttnn.from_torch(t, device=dev, layout=ttnn.TILE_LAYOUT, dtype=ttnn.float32, memory_config=mc)
cmp("fp32->bf8b", x, ttnn.L1_MEMORY_CONFIG, ttnn.bfloat8_b)
cmp("fp32->bf8b kw", x, ttnn.L1_MEMORY_CONFIG, output_dtype=ttnn.bfloat8_b)
cmp("fp32->bf16", x, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat16)
xb = ttnn.from_torch(t, device=dev, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=mc)
cmp("bf16->fp32", xb, ttnn.DRAM_MEMORY_CONFIG, ttnn.float32)
cmp("bf16->bf8b", xb, ttnn.DRAM_MEMORY_CONFIG, ttnn.bfloat8_b)
ttnn.close_device(dev)
