# py_fastpath piece timings: where the cached g6_zeros_like call spends host time (run via tt-probe.sh).


def main():
    import torch

    import time, statistics, ttnn, importlib, gc

    M = importlib.import_module("ttnn.operations.g6_zeros_like.g6_zeros_like")
    pd = M._pd
    zl = M.g6_zeros_like
    dev = ttnn.open_device(device_id=0)
    GEN = ttnn.generic_op.function
    ALLOC = ttnn.allocate_tensor_on_device.function

    def t(name, fn, n=400, sync=True):
        for _ in range(20):
            fn()
        ttnn.synchronize_device(dev)
        reps = []
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(n):
                fn()
            if sync:
                ttnn.synchronize_device(dev)
            reps.append((time.perf_counter() - t0) / n * 1e6)
        print(f"HB {name:52s} {statistics.median(reps):7.2f} us/call", flush=True)

    for form, (shape, dt, lay, kw) in {
        "rm_bf16": ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, {}),
        "L0_fp32": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, {}),
    }.items():
        print(f"HB === {form}", flush=True)
        x = ttnn.from_torch(torch.ones(shape), dtype=dt, layout=lay, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        o = zl(x, **kw)
        ttnn.synchronize_device(dev)
        t("stock ttnn.zeros_like", lambda: ttnn.zeros_like(x, **kw))
        t("g6 full call", lambda: zl(x, **kw))
        s = x.spec
        call = [c for es, c in sum(M._call_cache.values(), []) if es == s][0]
        t("python: empty lambda", lambda: None, sync=False)
        t("x.device()", lambda: x.device(), sync=False)
        t("x.device().id()", lambda: x.device().id(), sync=False)
        t("x.dtype", lambda: x.dtype, sync=False)
        t("x.layout", lambda: x.layout, sync=False)
        t("x.memory_config()", lambda: x.memory_config(), sync=False)
        t("x.spec", lambda: x.spec, sync=False)
        t("pd.knobs()", lambda: pd.knobs(), sync=False)
        s2 = x.spec
        t("spec == spec", lambda: s == s2, sync=False)
        mc = x.memory_config()
        t("hash(memory_config)", lambda: hash(mc), sync=False)
        key = (x.device().id(), x.dtype, x.layout, x.memory_config(), None, None, None, pd.knobs())
        t("hash(full key)", lambda: hash(key), sync=False)
        t("_call_cache.get(key)", lambda: M._call_cache.get(key), sync=False)
        t("is_tensor_storage_on_device", lambda: ttnn.is_tensor_storage_on_device(x), sync=False)
        # allocation + dealloc of the result (the result dies at once: this is alloc + free)
        t("allocate_tensor_on_device (wrapper) +free", lambda: ttnn.allocate_tensor_on_device(call.spec, dev))
        t("allocate .function (no wrapper) +free", lambda: ALLOC(call.spec, dev))
        t("allocate .function (x.device()) +free", lambda: ALLOC(call.spec, x.device()))
        keep = []

        def alloc_keep():
            keep.append(ALLOC(call.spec, dev))

        t("allocate .function, kept (no free)", alloc_keep, n=200)
        t("free of a kept tensor (deallocate)", lambda: ttnn.deallocate(keep.pop()) if keep else None, n=200)
        keep.clear()
        out = ALLOC(call.spec, dev)
        t("x.tensor_topology()", lambda: x.tensor_topology(), sync=False)
        topo = x.tensor_topology()
        t("out.update_tensor_topology(topo)", lambda: out.update_tensor_topology(topo), sync=False)
        t("out.buffer_address()", lambda: out.buffer_address(), sync=False)
        t("program.descriptor_for(out)", lambda: call.program.descriptor_for(out), sync=False)
        d = call.program.descriptor_for(out)
        t("generic_op wrapper, prebuilt desc", lambda: ttnn.generic_op([out], d))
        t("generic_op .function, prebuilt desc", lambda: GEN([out], d))
        d2 = call.program.descriptor_for(out)
        d2.custom_program_hash = (hash(pd.cache_key(out)) & 0x7FFFFFFFFFFFFFFF) | 1
        t("generic_op wrapper, prebuilt desc + custom hash", lambda: ttnn.generic_op([out], d2))
        t("generic_op .function, prebuilt desc + custom hash", lambda: GEN([out], d2))
        mrange = ttnn.MeshCoordinateRange(dev.shape)
        md = ttnn.MeshProgramDescriptor()
        md[mrange] = d2
        t("generic_op .function, MeshProgramDescriptor + hash", lambda: GEN([out], md))
        t("generic_op wrapper, no sync (enqueue only)", lambda: ttnn.generic_op([out], d2), n=100, sync=False)
        # kernels assignment on a held descriptor (in-place patch alternative)
        w = call.program._writer

        def patch_assign():
            w.common_runtime_args = [out.buffer_address()]
            d.kernels = [w]

        t("held desc: patch writer + d.kernels=[w]", patch_assign, sync=False)
        # composites: the real per-call sequence (fresh output each call, previous result freed)
        holder = [None]

        def seq_current():
            o2 = ALLOC(call.spec, dev)
            o2.update_tensor_topology(x.tensor_topology())
            GEN([o2], call.program.descriptor_for(o2))
            holder[0] = o2

        t("SEQ alloc+topo+descriptor_for+GEN (fresh out)", seq_current)

        def seq_noprog():
            o2 = ALLOC(call.spec, dev)
            holder[0] = o2

        t("SEQ alloc only, hold last (alloc+free prev)", seq_noprog)
        dcache = {}
        hsh = (hash(pd.cache_key(out)) & 0x7FFFFFFFFFFFFFFF) | 1

        def seq_addr():
            o2 = ALLOC(call.spec, dev)
            a = o2.buffer_address()
            dd = dcache.get(a)
            if dd is None:
                dd = call.program.descriptor_for(o2)
                dd.custom_program_hash = hsh
                dcache[a] = dd
            GEN([o2], dd)
            holder[0] = o2

        t("SEQ alloc+addr-cached desc(+hash)+GEN", seq_addr)
        print(f"HB addr cache size {len(dcache)}", flush=True)
        dcache2 = {}

        def seq_addr_nohash():
            o2 = ALLOC(call.spec, dev)
            a = o2.buffer_address()
            dd = dcache2.get(a)
            if dd is None:
                dd = call.program.descriptor_for(o2)
                dcache2[a] = dd
            GEN([o2], dd)
            holder[0] = o2

        t("SEQ alloc+addr-cached desc(no hash)+GEN", seq_addr_nohash)

        def seq_same_out():
            GEN([out], d2)
            holder[0] = out

        t("SEQ GEN only on same out", seq_same_out)
        v = ttnn.to_torch(out)
        print(f"HB check all zero: {bool((v == 0).all())}", flush=True)
    ttnn.close_device(dev)


main()
