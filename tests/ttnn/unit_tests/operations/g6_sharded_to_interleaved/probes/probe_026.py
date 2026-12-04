# Device kernel ns, g6 vs native, on the Refinement 4 call forms (new paths).
import statistics, torch, ttnn
from ttnn.operations.g6_sharded_to_interleaved import g6_sharded_to_interleaved as g6

dev = ttnn.open_device(device_id=0)


def G(x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x1, y1))})


def mk(shape, dtype, layout, ml, shard, grid, orient=ttnn.ShardOrientation.ROW_MAJOR, tdt=torch.bfloat16):
    mc = ttnn.MemoryConfig(ml, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard, orient))
    return ttnn.from_torch(torch.randn(shape).to(tdt), dtype=dtype, layout=layout, device=dev, memory_config=mc)


H, W, B = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)
RM, TL = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
cases = {
    "rm_h_oob_320x32_16c": (
        mk((1, 1, 320, 32), ttnn.bfloat16, RM, H, (32, 32), G(1, 7)),
        (ttnn.DRAM_MEMORY_CONFIG,),
        {},
    ),
    "rm_h_5280x16_1c": (
        mk((1, 1, 5280, 16), ttnn.bfloat16, RM, H, (5280, 16), G(0, 0)),
        (ttnn.DRAM_MEMORY_CONFIG,),
        {},
    ),
    "rm_h_wide_64x90": (mk((1, 1, 64, 90), ttnn.bfloat16, RM, H, (32, 96), G(0, 1)), (ttnn.DRAM_MEMORY_CONFIG,), {}),
    "rm_blk_gn_2048x640": (
        mk((1, 1, 2048, 640), ttnn.bfloat16, RM, B, (256, 80), G(7, 7), ttnn.ShardOrientation.COL_MAJOR),
        (ttnn.L1_MEMORY_CONFIG,),
        {},
    ),
    "rm_blk_gn_8192x320": (
        mk((2, 1, 4096, 320), ttnn.bfloat16, RM, B, (1024, 40), G(7, 7), ttnn.ShardOrientation.COL_MAJOR),
        (ttnn.L1_MEMORY_CONFIG,),
        {},
    ),
    "tile_blk_128x1024": (
        mk((1, 1, 128, 1024), ttnn.bfloat16, TL, B, (64, 256), G(3, 1)),
        (ttnn.DRAM_MEMORY_CONFIG,),
        {},
    ),
    "fp32_w_32x40960_8c": (
        mk((1, 1, 32, 40960), ttnn.float32, TL, W, (32, 5120), G(7, 0), tdt=torch.float32),
        (ttnn.DRAM_MEMORY_CONFIG,),
        {},
    ),
    "fp32_h_5632x64_22c": (
        mk(
            (1, 1, 5632, 256),
            ttnn.bfloat16,
            TL,
            H,
            (256, 256),
            ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(5, 2)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 3), ttnn.CoreCoord(3, 3)),
                }
            ),
        ),
        (ttnn.DRAM_MEMORY_CONFIG,),
        {},
    ),
    "cvt_fp32_bf8b_1c": (
        mk((1, 1, 64, 64), ttnn.float32, TL, H, (64, 64), G(0, 0), tdt=torch.float32),
        (ttnn.L1_MEMORY_CONFIG, ttnn.bfloat8_b),
        {},
    ),
    "cvt_bf16_fp32_blk": (
        mk((1, 1, 256, 1024), ttnn.bfloat16, TL, B, (64, 256), G(3, 3)),
        (ttnn.DRAM_MEMORY_CONFIG,),
        {"output_dtype": ttnn.float32},
    ),
}
for name, (x, a, k) in cases.items():
    res = {}
    for impl in ("g6", "native"):
        ttnn.synchronize_device(dev)
        ttnn.ReadDeviceProfiler(dev)
        ttnn.get_latest_programs_perf_data()
        for _ in range(12):
            o = g6(x, *a, **k) if impl == "g6" else ttnn.sharded_to_interleaved(x, *a, **k)
            ttnn.deallocate(o)
        ttnn.synchronize_device(dev)
        ttnn.ReadDeviceProfiler(dev)
        progs = sorted(
            list(next(iter(ttnn.get_latest_programs_perf_data().values()))),
            key=lambda p: p.program_execution_uid.runtime_id,
        )
        ks = [p.program_analyses_results["DEVICE KERNEL DURATION [ns]"].duration for p in progs][-10:]
        res[impl] = statistics.median(ks)
    print(f"RES {name:22s} g6={res['g6']:8.1f} native={res['native']:8.1f} ratio={res['g6']/res['native']:.3f}")
ttnn.close_device(dev)
