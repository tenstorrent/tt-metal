# alloc_path bake-off: host us/call of output-allocation paths for g6_zeros_like + attribute equality.


def main():
    import torch

    import time, statistics, gc, ttnn, importlib
    from ttnn.operations.g6_zeros_like import g6_zeros_like as zl

    M = importlib.import_module("ttnn.operations.g6_zeros_like.g6_zeros_like")
    _core = ttnn._ttnn.operations.core
    RAW_ALLOC = _core.allocate_tensor_on_device
    dev = ttnn.open_device(device_id=0)
    print("CFG fast_runtime_mode", ttnn.CONFIG.enable_fast_runtime_mode, flush=True)
    print("TYPE ttnn.allocate_tensor_on_device", type(ttnn.allocate_tensor_on_device), flush=True)
    print("TYPE ttnn.empty_like", type(ttnn.empty_like), "ttnn.empty", type(ttnn.empty), flush=True)

    def t(name, fn, n=400, sync=False):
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

    def t_split(name, fn, n=400, free="drop"):
        """allocate n into a list (timed), then free in bulk (timed separately)."""
        a, f = [], []
        for _ in range(5):
            gc.collect()
            t0 = time.perf_counter()
            L = [fn() for _ in range(n)]
            t1 = time.perf_counter()
            if free == "dealloc":
                for o in L:
                    ttnn.deallocate(o)
                t2 = time.perf_counter()
                del L
            else:
                del L
                t2 = time.perf_counter()
            a.append((t1 - t0) / n * 1e6)
            f.append((t2 - t1) / n * 1e6)
        print(
            f"HB {name:52s} alloc {statistics.median(a):6.2f}  free({free}) {statistics.median(f):6.2f} us/call",
            flush=True,
        )

    def attrs(o):
        return (
            tuple(o.shape),
            tuple(o.padded_shape),
            o.dtype,
            o.layout,
            o.memory_config(),
            o.spec,
            o.tensor_topology(),
        )

    def eq(a, b):
        A, B = attrs(a), attrs(b)
        names = ("shape", "padded", "dtype", "layout", "memcfg", "spec", "topology")
        bad = [n for n, x, y in zip(names, A, B) if not (x == y)]
        return "EQUAL" if not bad else "DIFF:" + ",".join(bad)

    hs = ttnn.create_sharded_memory_config(
        (1, 1, 256, 64),
        core_grid=ttnn.CoreGrid(y=1, x=8),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=False,
    )
    forms = {
        "rm_bf16": ((1, 3, 2560), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {}),
        "L0_fp32": ((1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {}),
        "L2_bf8b": ((5, 1, 32, 256), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {}),
        "u16": ((1, 1, 32, 64), ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, {"dtype": ttnn.uint16}),
        "hs_l1_fp32": ((1, 1, 256, 64), ttnn.float32, ttnn.TILE_LAYOUT, hs, {}),
        "bf8_override(keep=False)": (
            (1, 1, 64, 64),
            ttnn.bfloat16,
            ttnn.TILE_LAYOUT,
            ttnn.DRAM_MEMORY_CONFIG,
            {"dtype": ttnn.bfloat8_b},
        ),
    }
    TIMED = {"rm_bf16", "L0_fp32", "hs_l1_fp32"}
    for form, (shape, dt, lay, mc, kw) in forms.items():
        print(f"HB === {form}", flush=True)
        x = ttnn.from_torch(torch.ones(shape), dtype=dt, layout=lay, device=dev, memory_config=mc)
        ref = zl(x, **kw)
        ttnn.synchronize_device(dev)
        call = [c for es, c in sum(M._call_cache.values(), []) if es == x.spec][-1]
        spec, keep = call.spec, call.keep_input_topology
        odt, olay, omc = call.form.dtype, call.form.layout, call.form.memory_config
        D = x.device()
        topo = x.tensor_topology()
        print(
            f"HB keep_input_topology={keep}  in_topo==fresh_topo: {topo == RAW_ALLOC(spec, D).tensor_topology()}",
            flush=True,
        )
        print(f"HB  topo in={topo!r}", flush=True)

        def raw_alloc_topo():
            o = RAW_ALLOC(spec, D)
            if keep:
                o.update_tensor_topology(topo)
            return o

        cands = {
            "A baseline ttnn.allocate_tensor_on_device(spec)+topo": lambda: M._output(x, None, spec, keep),
            "B raw _core.allocate_tensor_on_device(spec)+topo": lambda: (
                lambda o: (o.update_tensor_topology(x.tensor_topology()) if keep else None, o)[1]
            )(RAW_ALLOC(spec, x.device())),
            "B2 raw alloc, cached dev+topo objects": raw_alloc_topo,
            "C raw alloc(spec), no topo update": lambda: RAW_ALLOC(spec, D),
            "D ttnn.allocate_tensor_on_device(shape,dt,lay,dev,mc)": lambda: ttnn.allocate_tensor_on_device(
                x.shape, odt, olay, D, omc
            ),
            "D2 raw alloc(shape,dt,lay,dev,mc)": lambda: RAW_ALLOC(x.shape, odt, olay, D, omc),
            "E ttnn.empty(shape,dt,lay,dev,mc)": lambda: ttnn.empty(x.shape, odt, olay, D, omc),
            "F ttnn.empty_like(x, overrides)": lambda: ttnn.empty_like(x, dtype=odt, layout=olay, memory_config=omc),
            "F2 ttnn.empty_like(x) no kwargs": lambda: ttnn.empty_like(x),
        }
        for name, fn in cands.items():
            try:
                o = fn()
                status = eq(o, ref)
            except Exception as e:
                status = f"ERR {type(e).__name__}: {str(e)[:80]}"
            print(f"EQ {form:26s} {name:52s} {status}", flush=True)
        if form in TIMED:
            for name, fn in cands.items():
                if name.startswith("F2") and kw:
                    continue
                t(name, fn)
            t("A baseline, sync after each rep", lambda: M._output(x, None, spec, keep), sync=True)
            t("x.device()", lambda: x.device())
            t("x.tensor_topology()", lambda: x.tensor_topology())
            t("ttnn.full g6 call (reference)", lambda: zl(x, **kw), sync=True)
            t("stock ttnn.zeros_like (black box)", lambda: ttnn.zeros_like(x, **kw), sync=True)
            t_split("split A baseline", lambda: M._output(x, None, spec, keep))
            t_split("split A baseline", lambda: M._output(x, None, spec, keep), free="dealloc")
            t_split("split C raw no topo", lambda: RAW_ALLOC(spec, D))
            t_split("split F empty_like", lambda: ttnn.empty_like(x, dtype=odt, layout=olay, memory_config=omc))
    ttnn.close_device(dev)


main()
