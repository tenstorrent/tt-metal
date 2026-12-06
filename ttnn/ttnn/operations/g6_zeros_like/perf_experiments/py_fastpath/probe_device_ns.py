# py_fastpath: device kernel duration, real op program vs v4_table program (in-process device profiler).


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
    import statistics, ttnn, importlib.util

    P = "/localdev/pmilojevic/campaign/bh-qb-15/slots/chip2/ttnn/ttnn/operations/g6_zeros_like/perf_experiments/py_fastpath/fast.py"
    sp = importlib.util.spec_from_file_location("fast", P)
    F = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(F)
    dev = ttnn.open_device(device_id=0)
    ttnn.ReadDeviceProfiler(dev)
    ttnn.get_latest_programs_perf_data()

    def durations():
        ttnn.synchronize_device(dev)
        ttnn.ReadDeviceProfiler(dev)
        data = ttnn.get_latest_programs_perf_data()
        out = []
        for _, progs in data.items():
            for p in sorted(progs, key=lambda p: p.program_execution_uid.runtime_id):
                r = p.program_analyses_results
                key = "DEVICE KERNEL DURATION [ns]" if "DEVICE KERNEL DURATION [ns]" in r else None
                out.append(
                    (p.program_execution_uid.runtime_id, p.core_count, r[key].duration if key else None, sorted(r))
                )
        return out

    cases = {
        "rm_bf16": ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, {}),
        "L2_bf8b": ((5, 1, 32, 256), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, {}),
        "L0_fp32": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, {}),
    }
    first = True
    for order in (("baseline", "v4_table"), ("v4_table", "baseline")):
        for form, (shape, dt, lay, kw) in cases.items():
            x = ttnn.from_torch(
                torch.ones(shape), dtype=dt, layout=lay, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
            durations()
            for impl in order:
                fn = F.VARIANTS[impl]
                for _ in range(12):
                    o = fn(x, **kw)
                d = durations()
                if first:
                    print(f"DEV analyses: {d[0][3]}", flush=True)
                    first = False
                ns = [v for _, _, v, _ in d[1:] if v is not None]
                print(
                    f"DEV {form:8s} {impl:9s} programs={len(d)} cores={d[-1][1]} kernel_ns median={statistics.median(ns):.0f} min={min(ns)} max={max(ns)}",
                    flush=True,
                )
                assert bool((ttnn.to_torch(o) == 0).all())
    ttnn.close_device(dev)


main()
