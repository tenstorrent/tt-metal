# py_fastpath: time each variant in the probe's loop clock + the floor sequence (run via tt-probe.sh).


def main():
    import torch

    import time, statistics, ttnn, importlib.util, os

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
        print(f"HB device identity stable: {x.device() is x.device()}", flush=True)
        t("stock", lambda: ttnn.zeros_like(x))
        for name, fn in F.VARIANTS.items():
            t(name, lambda fn=fn: fn(x))
        hit = [h for es in F.v3_raw.memo.values() for h in es if h.spec == x.spec][0]
        t(
            "v3 MRU check only",
            lambda: (
                x.device() is hit.device
                and hit.overrides == (None, None, None)
                and x.spec == hit.spec
                and hit.knobs == F._pd.knobs()
            ),
            sync=False,
        )
        holder = [None]

        def floor():
            o = ALLOC(hit.call.spec, dev)
            o.update_tensor_topology(x.tensor_topology())
            GEN(
                [o],
                hit.descs[o.buffer_address()] if o.buffer_address() in hit.descs else hit.descs[next(iter(hit.descs))],
            )
            holder[0] = o

        t("floor alloc+topo+GEN(mesh desc) (dispatch addr may mismatch)", floor)

        def alloc_only():
            holder[0] = ALLOC(hit.call.spec, dev)

        t("alloc only (frees previous)", alloc_only)
        tgt = ttnn.from_torch(
            torch.ones(shape), dtype=dt, layout=lay, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        t("stock into optional", lambda: ttnn.zeros_like(x, optional_tensor=tgt))
        for name, fn in F.VARIANTS.items():
            t(name + " into optional", lambda fn=fn: fn(x, optional_tensor=tgt))
        v = ttnn.to_torch(F.v3_raw(x))
        print(f"HB v3 all zero: {bool((v == 0).all())}", flush=True)
        v = ttnn.to_torch(tgt)
        print(f"HB optional all zero: {bool((v == 0).all())}", flush=True)
    ttnn.close_device(dev)


main()
