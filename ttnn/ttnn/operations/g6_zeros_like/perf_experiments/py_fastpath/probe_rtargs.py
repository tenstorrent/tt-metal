# py_fastpath: is the 80-core generic_op cache-hit host cost the per-core runtime args? Empty inline kernel on the
# L0 plan's cores, (A) per-core [start,num] + common [addr] vs (B) common [addr] only (run via tt-probe.sh).


def main():
    import torch

    import time, statistics, ttnn, importlib

    pd = importlib.import_module("ttnn.operations.g6_zeros_like.g6_zeros_like_program_descriptor")
    dev = ttnn.open_device(device_id=0)
    GEN = ttnn.generic_op.function

    def t(name, fn, n=400):
        for _ in range(20):
            fn()
        ttnn.synchronize_device(dev)
        reps = []
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            ttnn.synchronize_device(dev)
            reps.append((time.perf_counter() - t0) / n * 1e6)
        print(f"HB {name:56s} {statistics.median(reps):7.2f} us/call", flush=True)

    SRC = "#include <cstdint>\nvoid kernel_main() { }\n"
    for form, (shape, dt, lay) in {
        "L0_fp32": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT),
        "rm_bf16": ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
    }.items():
        x = ttnn.from_torch(torch.ones(shape), dtype=dt, layout=lay, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        a = ttnn.allocate_tensor_on_device(x.spec, dev)
        b = ttnn.allocate_tensor_on_device(x.spec, dev)
        p = pd.plan(a)
        print(f"HB === {form} cores={len(p.cores)}", flush=True)
        rng = ttnn.MeshCoordinateRange(dev.shape)

        def mk(out, per_core, tag):
            rt = ttnn.RuntimeArgs()
            if per_core:
                for c in p.cores:
                    rt[c.core.x][c.core.y] = [c.start_page, c.num_pages]
            k = ttnn.KernelDescriptor(
                kernel_source=SRC,
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=p.all_cores,
                compile_time_args=[tag],
                runtime_args=rt,
                common_runtime_args=[out.buffer_address()],
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                ),
            )
            d = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])
            m = ttnn.MeshProgramDescriptor()
            m[rng] = d
            return m

        for per_core, tag in ((True, 1), (False, 2)):
            ma, mb = mk(a, per_core, tag), mk(b, per_core, tag)
            t(f"empty kernel, per_core_args={per_core}, same desc", lambda: GEN([a], ma))
            f = [0]

            def alt():
                f[0] ^= 1
                GEN([a], ma) if f[0] else GEN([b], mb)

            t(f"empty kernel, per_core_args={per_core}, alternating addr", alt)
    ttnn.close_device(dev)


main()
