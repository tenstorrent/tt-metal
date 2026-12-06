# py_fastpath: generic_op host cost vs descriptor reuse pattern, L0 (80 cores) and rm_bf16 (run via tt-probe.sh).


def main():
    import torch

    import time, statistics, ttnn, importlib.util

    P = "/localdev/pmilojevic/campaign/bh-qb-15/slots/chip2/ttnn/ttnn/operations/g6_zeros_like/perf_experiments/py_fastpath/fast.py"
    sp = importlib.util.spec_from_file_location("fast", P)
    F = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(F)
    dev = ttnn.open_device(device_id=0)
    ALLOC = ttnn.allocate_tensor_on_device.function
    GEN = ttnn.generic_op.function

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

    for form, (shape, dt, lay) in {
        "rm_bf16": ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
        "L0_fp32": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT),
    }.items():
        print(f"HB === {form}", flush=True)
        x = ttnn.from_torch(torch.ones(shape), dtype=dt, layout=lay, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        F.v3_raw(x)
        F.v3_raw(x)
        hit = [h for es in F.v3_raw.memo.values() for h in es if h.spec == x.spec][0]
        a = ALLOC(hit.call.spec, dev)
        b = ALLOC(hit.call.spec, dev)
        da = F._make  # noqa
        pa = hit.call.program.descriptor_for(a)
        pb = hit.call.program.descriptor_for(b)
        rng = ttnn.MeshCoordinateRange(dev.shape)
        ma = ttnn.MeshProgramDescriptor()
        ma[rng] = pa
        mb = ttnn.MeshProgramDescriptor()
        mb[rng] = pb
        t("GEN same out, mesh desc", lambda: GEN([a], ma))
        flip = [0]

        def alt():
            flip[0] ^= 1
            GEN([a], ma) if flip[0] else GEN([b], mb)

        t("GEN alternating 2 outs, mesh desc", alt)
        t("GEN same out, ProgramDescriptor", lambda: GEN([a], pa))
        t("GEN no sync, same out, mesh", lambda: GEN([a], ma), n=100, sync=False)
        miss = [0]
        holder = [None]

        def floor():
            o = ALLOC(hit.call.spec, dev)
            o.update_tensor_topology(x.tensor_topology())
            d = hit.descs.get(o.buffer_address())
            if d is None:
                miss[0] += 1
                d = next(iter(hit.descs.values()))
            GEN([o], d)
            holder[0] = o

        t("floor alloc+topo+GEN", floor)
        print(f"HB floor misses {miss[0]} descs {len(hit.descs)}", flush=True)
        t("v3_raw", lambda: F.v3_raw(x))
        descs = {}

        def getd(o):
            ad = o.buffer_address()
            d = descs.get(ad)
            if d is None:
                m = ttnn.MeshProgramDescriptor()
                m[rng] = hit.call.program.descriptor_for(o)
                descs[ad] = m
                d = m
            return d

        def e1():
            holder[0] = ALLOC(hit.call.spec, dev)
            GEN([a], ma)

        t("E1 alloc (free prev) + GEN on fixed a", e1)

        def e2():
            o = ALLOC(hit.call.spec, dev)
            GEN([o], getd(o))
            holder[0] = o

        t("E2 alloc (free prev) + GEN on o, correct desc", e2)

        def e3():
            o = ALLOC(hit.call.spec, dev)
            GEN([o], ma)
            holder[0] = o

        t("E3 alloc (free prev) + GEN on o, desc of a", e3)
        ring = [None] * 4
        k = [0]

        def e4():
            o = ALLOC(hit.call.spec, dev)
            GEN([o], getd(o))
            k[0] = (k[0] + 1) % 4
            ring[k[0]] = o

        t("E4 alloc (free 4th prev) + GEN on o, correct desc", e4)
        print(f"HB descs {len(descs)}", flush=True)

        def e6():
            o = ALLOC(hit.call.spec, dev)
            o.update_tensor_topology(x.tensor_topology())
            GEN([o], getd(o))
            holder[0] = o

        t("E6 = E2 + update_tensor_topology", e6)

        def e7():
            o = ALLOC(hit.call.spec, dev)
            GEN([o], getd(o))
            holder[0] = o

        t("E7 = E2 again (order check)", e7)
        t("v3_raw again", lambda: F.v3_raw(x))

        def e8():
            holder[0] = F.v3_raw(x)

        t("v3_raw, result held in holder", e8)
        print(
            f"HB v3 stats {F.v3_raw.stats} descs {[len(h.descs) for es in F.v3_raw.memo.values() for h in es]}",
            flush=True,
        )
        import cProfile, pstats, io

        pr = cProfile.Profile()
        pr.enable()
        for _ in range(200):
            holder[0] = F.v3_raw(x)
        ttnn.synchronize_device(dev)
        pr.disable()
        sio = io.StringIO()
        pstats.Stats(pr, stream=sio).sort_stats("tottime").print_stats(8)
        for line in sio.getvalue().splitlines():
            print("HB PROF " + line, flush=True)
        flip2 = [0]

        def e5():
            flip2[0] ^= 1
            GEN([b], ma) if flip2[0] else GEN([a], mb)

        t("E5 alternating, tensor/desc mismatched", e5)
        print(f"HB descs after {len(hit.descs)}", flush=True)
    ttnn.close_device(dev)


main()
