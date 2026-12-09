import torch, ttnn, traceback
from ttnn.operations.gen_move import gen_move, last_plan
import sys

OUT = open("/tmp/g6probe.txt", "w")
import builtins

_p = builtins.print


def print(*a, **k):
    _p(*a, file=OUT, flush=True)


dev = ttnn.open_device(device_id=0)


def run(shape, dt, lay, mc, hole_shape=None, out_mc=None, fn=gen_move):
    T = (
        torch.randn(shape)
        if dt in (ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b)
        else torch.randint(0, 100, shape).to(torch.int32)
    )
    h = (
        ttnn.from_torch(
            torch.zeros(hole_shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc
        )
        if hole_shape
        else None
    )
    x = ttnn.from_torch(T, dtype=dt, layout=lay, device=dev, memory_config=mc)
    ref = ttnn.to_torch(x)
    if h is not None:
        ttnn.deallocate(h)
    o = fn(x) if out_mc is None else fn(x, memory_config=out_mc)
    ok = torch.equal(ttnn.to_torch(o), ref)
    print(
        "R",
        shape,
        dt,
        lay,
        mc.buffer_type,
        str(mc.memory_layout),
        "->",
        None if out_mc is None else (out_mc.buffer_type, str(out_mc.memory_layout)),
        "ok" if ok else "MISMATCH",
        last_plan(),
        o.memory_config() == (out_mc or mc),
    )
    ttnn.deallocate(o)


def sh(layout, shape_hw, grid, bt=ttnn.BufferType.L1):
    return ttnn.MemoryConfig(
        layout,
        bt,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(*grid))}),
            list(shape_hw),
            ttnn.ShardOrientation.ROW_MAJOR,
        ),
    )


cases = [
    ((1, 12, 40, 256), ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, (1, 1, 32, 32)),
    ((1, 12, 40, 256), ttnn.float32, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, (1, 1, 256, 256)),
    ((1, 60, 64, 256), ttnn.float32, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, (1, 1, 32, 32)),
    ((2, 3, 40, 64), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, (1, 1, 32, 32)),
    ((2, 3, 40, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.L1_MEMORY_CONFIG, (1, 1, 32, 32)),
    ((2, 3, 40, 64), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT, ttnn.L1_MEMORY_CONFIG, (1, 1, 32, 32)),
    ((1, 1, 8000, 64), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.L1_MEMORY_CONFIG, (1, 1, 32, 32)),
    (
        (1, 1, 256, 256),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        sh(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (32, 256), (7, 0)),
        (1, 1, 32, 32),
    ),
    (
        (1, 1, 256, 256),
        ttnn.float32,
        ttnn.ROW_MAJOR_LAYOUT,
        sh(ttnn.TensorMemoryLayout.BLOCK_SHARDED, (64, 64), (3, 3)),
        (1, 1, 32, 32),
    ),
]
for c in cases:
    try:
        run(*c)
    except Exception as e:
        print("ERR", c[:2], type(e).__name__, str(e)[:300])
        traceback.print_exc(limit=4, file=OUT)
for mi, mo in [
    (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
    (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
    (ttnn.L1_MEMORY_CONFIG, sh(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (32, 256), (7, 0))),
    (ttnn.DRAM_MEMORY_CONFIG, sh(ttnn.TensorMemoryLayout.BLOCK_SHARDED, (64, 64), (3, 3))),
    (
        sh(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (256, 32), (7, 0)),
        sh(ttnn.TensorMemoryLayout.BLOCK_SHARDED, (64, 64), (3, 3)),
    ),
]:
    for lay in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT):
        try:
            run((1, 1, 256, 256), ttnn.bfloat16, lay, mi, None, mo)
        except Exception as e:
            print("ERR", type(e).__name__, str(e)[:300])
ttnn.close_device(dev)
