# Perf 1 coordinator: device kernel duration of the graduated op on the guard set (in-process device profiler;
# this build has no tracy). Median over 11 launches after the first.


def main():
    import torch

    import os

    os.environ.update(
        {
            "TT_METAL_DEVICE_PROFILER": "1",
            "TT_METAL_PROFILER_MID_RUN_DUMP": "1",
            "TT_METAL_PROFILER_CPP_POST_PROCESS": "1",
            "TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES": "1",
        }
    )
    import statistics, ttnn
    from ttnn.operations.g6_zeros_like import g6_zeros_like as zl

    dev = ttnn.open_device(device_id=0)
    ttnn.ReadDeviceProfiler(dev)
    ttnn.get_latest_programs_perf_data()

    def durations():
        ttnn.synchronize_device(dev)
        ttnn.ReadDeviceProfiler(dev)
        out = []
        for _, progs in ttnn.get_latest_programs_perf_data().items():
            for p in sorted(progs, key=lambda p: p.program_execution_uid.runtime_id):
                r = p.program_analyses_results
                if "DEVICE KERNEL DURATION [ns]" in r:
                    out.append((p.core_count, r["DEVICE KERNEL DURATION [ns]"].duration))
        return out

    hs8 = lambda s: ttnn.create_sharded_memory_config(
        s, core_grid=ttnn.CoreGrid(y=1, x=8), strategy=ttnn.ShardStrategy.HEIGHT
    )
    cases = {
        "rm_bf16": ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {}, False),
        "L2_bf8b": ((5, 1, 32, 256), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {}, False),
        "L0_fp32": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {}, False),
        "L1_fp32_opt": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {}, True),
        "rm_fp32": ((1, 12, 128, 128), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {}, False),
        "hs_l1_fp32": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, hs8((1, 12, 128, 128)), {}, False),
    }
    for form, (shape, dt, lay, mc, kw, opt) in cases.items():
        x = ttnn.from_torch(torch.ones(shape), dtype=dt, layout=lay, device=dev, memory_config=mc)
        o = zl(x, **kw) if opt else None
        durations()
        for _ in range(12):
            r = zl(x, optional_tensor=o, **kw) if opt else zl(x, **kw)
        d = durations()
        ns = [v for _, v in d[1:]]
        print(
            f"DEV {form:12s} programs={len(d)} cores={d[-1][0]} kernel_ns median={statistics.median(ns):.0f} min={min(ns)} max={max(ns)}",
            flush=True,
        )
        assert bool((ttnn.to_torch(r) == 0).all())
    ttnn.close_device(dev)


main()
