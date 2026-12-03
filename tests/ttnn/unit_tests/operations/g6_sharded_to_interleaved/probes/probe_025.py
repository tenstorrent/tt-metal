# Device kernel ns of the production scenarios (auto plan), in-process profiler (no Tracy build here).
import statistics, torch, ttnn
from ttnn.operations.g6_sharded_to_interleaved import g6_sharded_to_interleaved as g6

dev = ttnn.open_device(device_id=0)
CASES = {
    "p2": (
        (1, 5120),
        ttnn.bfloat16,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        (32, 160),
        (((0, 0), (7, 3)),),
        ttnn.DRAM_MEMORY_CONFIG,
    ),
    "p2l1": (
        (1, 5120),
        ttnn.bfloat16,
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        (32, 160),
        (((0, 0), (7, 3)),),
        ttnn.L1_MEMORY_CONFIG,
    ),
    "p1": (
        (1, 128, 256, 32),
        ttnn.bfloat8_b,
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        (320, 32),
        (((0, 0), (10, 8)), ((0, 9), (3, 9))),
        ttnn.L1_MEMORY_CONFIG,
    ),
}
for name, (shape, dtype, scheme, shard, grid, omc) in CASES.items():
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*a), ttnn.CoreCoord(*b)) for a, b in grid])
    mc = ttnn.MemoryConfig(scheme, ttnn.BufferType.L1, ttnn.ShardSpec(crs, shard, ttnn.ShardOrientation.ROW_MAJOR))
    x = ttnn.from_torch(
        torch.randn(shape).to(torch.bfloat16), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc
    )
    for impl in ("g6", "native"):
        ttnn.synchronize_device(dev)
        ttnn.ReadDeviceProfiler(dev)
        ttnn.get_latest_programs_perf_data()
        for _ in range(12):
            o = g6(x, omc) if impl == "g6" else ttnn.sharded_to_interleaved(x, omc)
            ttnn.deallocate(o)
        ttnn.synchronize_device(dev)
        ttnn.ReadDeviceProfiler(dev)
        data = ttnn.get_latest_programs_perf_data()
        progs = sorted(list(next(iter(data.values()))), key=lambda p: (p.program_execution_uid.runtime_id))
        ks = [
            p.program_analyses_results["DEVICE KERNEL DURATION [ns]"].duration
            for p in progs
            if "DEVICE KERNEL DURATION [ns]" in p.program_analyses_results
        ]
        fw = [
            p.program_analyses_results["DEVICE FW DURATION [ns]"].duration
            for p in progs
            if "DEVICE FW DURATION [ns]" in p.program_analyses_results
        ]
        ks, fw = ks[-10:], fw[-10:]
        print(
            f"RES {name:5s} {impl:6s} n={len(ks)} kernel med={statistics.median(ks):.1f} min={min(ks)} fw med={statistics.median(fw):.1f}"
        )
    if name == "p1":
        print("RES keys", sorted(progs[-1].program_analyses_results.keys()))
ttnn.close_device(dev)
