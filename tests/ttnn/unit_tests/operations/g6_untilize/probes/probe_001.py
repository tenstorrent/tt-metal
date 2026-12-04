import torch, ttnn
from ttnn.operations.g6_untilize import g6_untilize

dev = ttnn.open_device(device_id=0)


def run(shape, dtype, tdtype, mc=ttnn.DRAM_MEMORY_CONFIG, **kw):
    try:
        if tdtype in (torch.int32,):
            x = torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
        else:
            x = torch.randn(shape, dtype=tdtype)
        t = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
        ref = ttnn.to_torch(ttnn.untilize(t, **kw))
        out = g6_untilize(t, **kw)
        got = ttnn.to_torch(out)
        so = ttnn.untilize(t, **kw)
        meta = (
            list(out.shape) == list(so.shape),
            list(out.padded_shape) == list(so.padded_shape),
            out.dtype == so.dtype,
            out.memory_config() == so.memory_config(),
        )
        ok = torch.equal(
            got.view(-1).view(torch.uint8) if got.dtype != torch.bfloat16 else got.view(torch.int16),
            ref.view(-1).view(torch.uint8) if ref.dtype != torch.bfloat16 else ref.view(torch.int16),
        )
        print("OK" if ok and all(meta) else "BAD", shape, dtype, meta, ok)
    except Exception as e:
        print("ERR", shape, dtype, type(e).__name__, str(e)[:300])


run((1, 1, 32, 128), ttnn.uint32, torch.int32)
run((1, 1, 32, 128), ttnn.int32, torch.int32)
run((2, 3, 50, 70), ttnn.float32, torch.float32)
run((1, 1, 32, 128), ttnn.bfloat16, torch.bfloat16)
run((2, 3, 50, 70), ttnn.bfloat16, torch.bfloat16)
run((4, 256, 512), ttnn.bfloat16, torch.bfloat16, use_multicore=False)
run((2, 2, 256, 512), ttnn.bfloat8_b, torch.bfloat16)
run((64, 96), ttnn.bfloat16, torch.bfloat16, mc=ttnn.L1_MEMORY_CONFIG)
run(
    (1, 1, 32, 1024),
    ttnn.bfloat16,
    torch.bfloat16,
    mc=ttnn.L1_MEMORY_CONFIG,
    use_multicore=True,
    sub_core_grids=ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))}),
)
hs = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
        [64, 256],
        ttnn.ShardOrientation.ROW_MAJOR,
    ),
)
ws = ttnn.MemoryConfig(
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.BufferType.L1,
    ttnn.ShardSpec(
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))}),
        [256, 64],
        ttnn.ShardOrientation.ROW_MAJOR,
    ),
)
run((1, 1, 256, 256), ttnn.bfloat16, torch.bfloat16, mc=hs)
run((1, 1, 256, 256), ttnn.bfloat16, torch.bfloat16, mc=hs, memory_config=ws)
run((1, 1, 256, 256), ttnn.uint32, torch.int32, mc=ws, memory_config=hs)
run((1, 1, 256, 256), ttnn.float32, torch.float32, mc=ws)
ttnn.close_device(dev)
